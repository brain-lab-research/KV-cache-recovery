import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm


@contextmanager
def deployment_quantizer_only(model):
    """Temporarily remove training-only cache-path surrogates.

    Recovery trains with ``use_cache=False``, where ``quant_approx`` receives
    the full-precision attention output and stands in for the quantizer.  A
    cached generation instead already computes the deployed quantized output;
    applying the surrogate there would evaluate ``f(Q(z))`` rather than the
    deployed model ``Q(z)``.  Always restore the exact modules, including when
    generation raises.
    """

    removed = []
    try:
        layers = getattr(getattr(model, "model", None), "layers", ())
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "quant_approx"):
                removed.append((attn, attn.quant_approx))
                attn.quant_approx = None
        yield
    finally:
        for attn, quant_approx in removed:
            attn.quant_approx = quant_approx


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
    output_dir: str = "./finetuned_model"
    save_total_limit: int = 2

    eval_samples: int = 3
    max_new_tokens: int = 128

    num_trainable_layers: int = 3
    train_lm_head: bool = True
    train_norm: bool = True


class GenericCausalLMTrainer:

    def __init__(self, model, tokenizer, args: TrainingArgs):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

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

        print(f"Will train self_attn.o_proj in layers: {self.trainable_layers}")
        print(f"Will train lm_head: {args.train_lm_head}")
        print(f"Will train norm: {args.train_norm}")

        os.makedirs(self.args.output_dir, exist_ok=True)

        self._freeze_selected_layers()
        self._convert_dtypes_for_gradient_flow()
        self._log_trainable_parameters()

        self.global_step = 0

    def _freeze_selected_layers(self):
        for p in self.model.parameters():
            p.requires_grad = False

        trainable_params_cnt = 0

        for layer_idx in self.trainable_layers:
            layer = self.model.model.layers[layer_idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
                for _, p in layer.self_attn.o_proj.named_parameters(recurse=False):
                    p.requires_grad = True
                    trainable_params_cnt += p.numel()
                print(f"Unfroze self_attn.o_proj in layer {layer_idx}")
            else:
                print(f"Warning: Layer {layer_idx} does not have self_attn.o_proj")

        if self.args.train_norm and hasattr(self.model.model, "norm"):
            for _, p in self.model.model.norm.named_parameters():
                p.requires_grad = True
                trainable_params_cnt += p.numel()
            print("Unfroze model.norm")

        if self.args.train_lm_head and hasattr(self.model, "lm_head"):
            for _, p in self.model.lm_head.named_parameters(recurse=False):
                p.requires_grad = True
                trainable_params_cnt += p.numel()
            print("Unfroze lm_head")

        if hasattr(self.model.model, "embed_tokens"):
            if self.model.model.embed_tokens.weight.requires_grad:
                print("embed_tokens requires gradients! Freezing...")
                self.model.model.embed_tokens.weight.requires_grad = False

        total_params = sum(p.numel() for p in self.model.parameters())
        print(
            f"Trainable params: {trainable_params_cnt:,} out of {total_params:,} "
            f"({100 * trainable_params_cnt / total_params:.6f}%)"
        )

    def _convert_module_to_float32(self, module, name: str):
        params = list(module.named_parameters())
        if not params:
            return
        old_dtype = params[0][1].dtype
        for _, p in params:
            p.data = p.data.to(dtype=torch.float32)
        print(f"  {name} converted from {old_dtype} to float32 (in-place)")

    def _convert_dtypes_for_gradient_flow(self):
        if hasattr(self.model.model, "norm"):
            self._convert_module_to_float32(self.model.model.norm, "model.norm")

        if hasattr(self.model, "lm_head"):
            self._convert_module_to_float32(self.model.lm_head, "lm_head")

        if not self.trainable_layers:
            print("No trainable layers, dtype conversion for layers not required")
            return

        first_trainable = min(self.trainable_layers)
        print(f"First trainable layer: {first_trainable}")

        for layer_idx in range(first_trainable, self.num_layers):
            layer = self.model.model.layers[layer_idx]
            self._convert_module_to_float32(layer, f"Layer {layer_idx}")

        print("All required layers converted to float32")

    def _log_trainable_parameters(self):
        trainable_params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        if trainable_params:
            print("\nTrainable parameters:")
            for n, p in trainable_params:
                print(f"  {n}: {p.shape} ({p.dtype})")
        else:
            print("\nWarning: No trainable parameters!")

        print("\nData types by layer:")
        first_trainable = min(self.trainable_layers) if self.trainable_layers else None
        for layer_idx in range(self.num_layers):
            layer = self.model.model.layers[layer_idx]
            params = list(layer.parameters())
            if not params:
                continue
            dtype = params[0].dtype
            trainable = any(p.requires_grad for p in layer.parameters())
            marker = "★" if layer_idx == first_trainable else " "
            print(f"  {marker} Layer {layer_idx:2d}: {dtype} ({'TRAIN' if trainable else 'frozen'})")

        if hasattr(self.model.model, "norm"):
            params = list(self.model.model.norm.parameters())
            if params:
                d = params[0].dtype
                t = any(p.requires_grad for p in self.model.model.norm.parameters())
                print(f"  norm: {d} ({'TRAIN' if t else 'frozen'})")

        if hasattr(self.model, "lm_head"):
            params = list(self.model.lm_head.parameters())
            if params:
                d = params[0].dtype
                t = self.model.lm_head.weight.requires_grad
                print(f"  lm_head: {d} ({'TRAIN' if t else 'frozen'})")

    def generate_answer(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        if max_new_tokens is None:
            max_new_tokens = self.args.max_new_tokens

        self.model.eval()
        with deployment_quantizer_only(self.model):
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

    def train_step(self, batch: Dict[str, Any]):
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        loss_mask = batch.get("loss_mask", None)
        if loss_mask is not None:
            if loss_mask.dim() == 1 and not loss_mask.any():
                return None

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )

        loss = outputs.loss

        logits = outputs.logits.detach()
        if not torch.isfinite(logits).all():
            print(f"NaN/Inf in logits! min/max: {logits.min().item():.4f} / {logits.max().item():.4f}")
        return loss

    def train(
        self,
        train_dataset,
        eval_dataset=None,
        train_collate_fn: Optional[Callable] = None,
        eval_collate_fn: Optional[Callable] = None,
        generation_eval_fn: Optional[Callable[[Any, "GenericCausalLMTrainer", int], Dict[str, float]]] = None,
    ):

        print("\n" + "=" * 60)
        print("Starting CausalLM training (generic trainer)")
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
            print("\nEvaluation BEFORE training (generation):")
            _ = generation_eval_fn(
                eval_dataset,
                self,
                num_samples=self.args.eval_samples,
            )

        for epoch in range(self.args.num_train_epochs):
            print("\n" + "=" * 60)
            print(f"Epoch {epoch + 1}/{self.args.num_train_epochs}")
            print("=" * 60)

            self.model.train()
            self._convert_dtypes_for_gradient_flow()

            total_loss = 0.0
            step_in_epoch = 0

            optimizer.zero_grad(set_to_none=True)

            for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
                try:
                    loss = self.train_step(batch)
                except Exception as e:
                    print(f"Exception at step {step}: {e}")
                    torch.cuda.empty_cache()
                    continue

                if loss is None:
                    continue

                if not torch.isfinite(loss):
                    print(f"\nNaN/Inf loss at step {step}, skipping batch.")
                    self._debug_batch(batch)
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


            self.save_checkpoint(epoch, avg_loss)
            
        if eval_dataset is not None and self.args.eval_samples > 0 and generation_eval_fn is not None:
            print(f"\nEvaluation AFTER training (generation):")
            _ = generation_eval_fn(
                eval_dataset,
                self,
                num_samples=self.args.eval_samples,
            )

    def evaluate(self, eval_loader: DataLoader) -> float:
        self.model.eval()
        self.model.half()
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

    def _debug_batch(self, batch: Dict[str, Any]):
        input_ids = batch["input_ids"]
        labels = batch["labels"]

        print("  input_ids shape:", input_ids.shape)
        print("  labels shape:", labels.shape)

        num_targets = (labels != -100).sum().item()
        print("  Number of target tokens in batch:", num_targets)

        try:
            first_ids = input_ids[0]
            first_labels = labels[0]
            print("  Example 0: first 100 tokens input_ids:", first_ids[:100].tolist())
            print("  Example 0: first 100 tokens labels:", first_labels[:100].tolist())
            print("  Decoded text (truncated):")
            print(self.tokenizer.decode(first_ids, skip_special_tokens=False)[:500])
        except Exception as e:
            print("  Error decoding batch:", e)

    def save_checkpoint(self, epoch, loss):
        ckpt_path = os.path.join(self.args.output_dir, f"checkpoint-epoch-{epoch + 1}.pt")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": self.model.state_dict(),
                "loss": loss,
                "trainable_layers": self.trainable_layers,
                "train_lm_head": self.args.train_lm_head,
                "global_step": self.global_step,
                "args": vars(self.args),
            },
            ckpt_path,
        )
        print(f"Checkpoint saved: {ckpt_path}")
