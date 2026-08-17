import os
import math
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


class LoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        self.original = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

        self.lora_A = nn.Linear(original_linear.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, original_linear.out_features, bias=False)
        self.lora_A = self.lora_A.to(torch.float32)
        self.lora_B = self.lora_B.to(torch.float32)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.lora_A = self.lora_A.to(torch.float32)
        self.lora_B = self.lora_B.to(torch.float32)

        original_out = self.original(x)
        x_f32 = x.to(torch.float32)
        lora_out = self.lora_B(self.dropout(self.lora_A(x_f32))) * self.scaling

        return original_out + lora_out.to(x.dtype)


@dataclass
class TrainingArgs:
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_train_epochs: int = 1
    max_grad_norm: float = 1.0
    warmup_steps: int = 0

    logging_steps: int = 20
    output_dir: str = "./finetuned_model_lora"
    save_total_limit: int = 2

    eval_samples: int = 3
    max_new_tokens: int = 128

    num_trainable_layers: int = 3
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05


class GenericCausalLMLoRATrainer:
    def __init__(self, model, tokenizer, args: TrainingArgs):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.lora_r = getattr(args, 'lora_r', 8)
        self.lora_alpha = getattr(args, 'lora_alpha', 16)
        self.lora_dropout = getattr(args, 'lora_dropout', 0.05)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.num_layers = len(self.model.model.layers)

        if args.num_trainable_layers > 0:
            self.trainable_layers = list(
                range(
                    self.num_layers - min(args.num_trainable_layers, self.num_layers),
                    self.num_layers,
                )
            )
        else:
            self.trainable_layers = []

        self.num_trainable_layers = args.num_trainable_layers
        self.original_o_proj = {}

        os.makedirs(self.args.output_dir, exist_ok=True)

        self._freeze_selected_layers()
        self._log_trainable_parameters()

        self.global_step = 0

    def _freeze_selected_layers(self):
        for p in self.model.parameters():
            p.requires_grad = False

        trainable_params_cnt = 0

        for layer_idx in self.trainable_layers:
            layer = self.model.model.layers[layer_idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
                original_o_proj = layer.self_attn.o_proj
                self.original_o_proj[layer_idx] = original_o_proj

                lora_o_proj = LoRALinear(
                    original_o_proj,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout
                )
                lora_o_proj = lora_o_proj.to(original_o_proj.weight.device)
                layer.self_attn.o_proj = lora_o_proj

                for name, param in lora_o_proj.named_parameters():
                    if "lora_" in name:
                        param.requires_grad = True
                        trainable_params_cnt += param.numel()

                print(f"LoRA applied to layer {layer_idx} (o_proj)")

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable params: {trainable_params_cnt:,} out of {total_params:,} "
              f"({100 * trainable_params_cnt / total_params:.4f}%)")

    def restore_original_o_proj(self):
        for layer_idx, original_o_proj in self.original_o_proj.items():
            layer = self.model.model.layers[layer_idx]
            if hasattr(layer, "self_attn"):
                layer.self_attn.o_proj = original_o_proj
                print(f"Restored original o_proj for layer {layer_idx}")

        self.original_o_proj.clear()

    def _log_trainable_parameters(self):
        trainable_params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

        if trainable_params:
            print("\nTrainable parameters (expected only LoRA layers):")
            for n, p in trainable_params:
                print(f"  {n}: {p.shape} ({p.dtype})")
        else:
            print("\nWarning: No trainable parameters (LoRA may not have been applied).")

        print("\nData types by layer (base_model):")
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model"):
            base = self.model.base_model
        else:
            base = self.model

        num_layers = len(base.model.layers)
        for layer_idx in range(num_layers):
            layer = base.model.layers[layer_idx]
            dtype = next(layer.parameters()).dtype
            trainable = any(
                p.requires_grad
                for n, p in self.model.named_parameters()
                if f"layers.{layer_idx}." in n
            )
            print(f"  Layer {layer_idx:2d}: {dtype} ({'TRAIN' if trainable else 'frozen'})")

        if hasattr(base, "norm"):
            d = next(base.norm.parameters()).dtype
            t = any("norm" in n and p.requires_grad for n, p in self.model.named_parameters())
            print(f"  base_model.model.norm: {d} ({'TRAIN' if t else 'frozen'})")

        if hasattr(self.model.base_model, "lm_head"):
            d = next(self.model.base_model.lm_head.parameters()).dtype
            t = any("lm_head" in n and p.requires_grad for n, p in self.model.named_parameters())
            print(f"  base_model.lm_head: {d} ({'TRAIN' if t else 'frozen'})")

    def generate_answer(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        if max_new_tokens is None:
            max_new_tokens = self.args.max_new_tokens

        self.model.eval()
        with torch.no_grad():
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text.strip()

    def train_step(self, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        loss_mask = batch.get("loss_mask", None)
        if loss_mask is not None and loss_mask.dim() == 1 and not loss_mask.any():
            return None

        if input_ids.ndim != 2 or labels.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids/labels, got "
                f"input_ids.shape={input_ids.shape}, labels.shape={labels.shape}"
            )
        if input_ids.shape != labels.shape:
            raise ValueError(
                f"input_ids and labels shapes don't match: "
                f"{input_ids.shape} vs {labels.shape}"
            )
        if input_ids.size(0) == 0:
            raise ValueError("Empty batch: input_ids.size(0) == 0")

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=True,
        )
        loss = outputs.loss

        logits = outputs.logits.detach()
        if not torch.isfinite(logits).all():
            print(f"NaN/Inf in logits! min/max: {logits.min().item()} / {logits.max().item()}")

        return loss

    def train(
        self,
        train_dataset,
        eval_dataset=None,
        train_collate_fn: Optional[Callable] = None,
        eval_collate_fn: Optional[Callable] = None,
        generation_eval_fn: Optional[Callable] = None,
    ):
        print("\n" + "=" * 60)
        print("Starting CausalLM training with LoRA (generic trainer)")
        print("=" * 60)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=train_collate_fn,
            num_workers=0,
        )

        if eval_dataset is not None:
            eval_loader = DataLoader(
                eval_dataset,
                batch_size=self.args.per_device_eval_batch_size,
                shuffle=False,
                collate_fn=eval_collate_fn,
                num_workers=0,
            )
        else:
            eval_loader = None

        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        if self.args.warmup_steps > 0:
            lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=self.args.warmup_steps,
            )
        else:
            lr_scheduler = None

        if eval_dataset is not None and self.args.eval_samples > 0 and generation_eval_fn is not None:
            print("\nEvaluation before training (generation):")
            generation_eval_fn(eval_dataset, self, num_samples=self.args.eval_samples)

        for epoch in range(self.args.num_train_epochs):
            print("\n" + "=" * 60)
            print(f"Epoch {epoch + 1}/{self.args.num_train_epochs}")
            print("=" * 60)

            self.model.train()
            total_loss = 0.0
            step_in_epoch = 0

            optimizer.zero_grad(set_to_none=True)

            for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
                try:
                    loss = self.train_step(batch)
                except Exception as e:
                    print(f"Exception at step {step}: {e}")
                    torch.cuda.empty_cache()
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if loss is None:
                    continue

                if not torch.isfinite(loss):
                    print(f"\nNaN/Inf loss at step {step}, skipping batch.")
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss = loss / self.args.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % self.args.gradient_accumulation_steps == 0:
                    bad_grad = False
                    grad_norm_sq = 0.0
                    for p in self.model.parameters():
                        if p.requires_grad and p.grad is not None:
                            g = p.grad.detach()
                            if not torch.isfinite(g).all():
                                bad_grad = True
                                print("NaN/Inf in gradient, resetting and skipping optimizer step.")
                                break
                            grad_norm_sq += (g.norm().item() ** 2)

                    if bad_grad:
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        grad_norm = grad_norm_sq ** 0.5
                        if grad_norm > self.args.max_grad_norm:
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in self.model.parameters() if p.requires_grad],
                                self.args.max_grad_norm,
                            )

                        optimizer.step()
                        if lr_scheduler is not None and self.global_step < self.args.warmup_steps:
                            lr_scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        self.global_step += 1

                total_loss += loss.item() * self.args.gradient_accumulation_steps
                step_in_epoch += 1
                avg_loss = total_loss / step_in_epoch

                if (step + 1) % self.args.logging_steps == 0:
                    print(f"Step {step + 1}, loss: {avg_loss:.4f}")

            print(f"\nAverage loss for epoch: {avg_loss:.4f}")

            if eval_loader is not None:
                eval_loss = self.evaluate(eval_loader)
                print(f"Eval loss after epoch {epoch + 1}: {eval_loss:.4f}")

        self.restore_original_o_proj()

        if eval_dataset is not None and self.args.eval_samples > 0 and generation_eval_fn is not None:
            print("\nEvaluation after train (generation):")
            generation_eval_fn(eval_dataset, self, num_samples=self.args.eval_samples)
            

    def evaluate(self, eval_loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        n_steps = 0

        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=True,
                )
                loss = outputs.loss
                if torch.isfinite(loss):
                    total_loss += loss.item()
                    n_steps += 1

        return total_loss / max(1, n_steps)
