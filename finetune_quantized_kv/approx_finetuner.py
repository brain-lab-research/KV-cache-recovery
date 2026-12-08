import os
import time
import gc
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Dataset
from tqdm.auto import tqdm

from simple_finetuner import GenericCausalLMTrainer, TrainingArgs


def freeze_surrogate_for_main_training(module: nn.Module) -> nn.Module:
    """Make a fitted surrogate a fixed gradient map for main-model training.

    The surrogate participates in autograd with respect to its input, but its
    own fitted parameters must not enter the main optimizer.  Otherwise the
    MLP/LSQ arms silently update more parameters than the STE/bypass arms.
    """
    module.eval()
    module.requires_grad_(False)
    for parameter in module.parameters():
        parameter.grad = None
    return module


def prompt_disjoint_activation_split(
    original_items,
    quantized_items,
    sequence_ranges,
    hidden_size,
    generator=None,
):
    """Split paired activations by complete decoded prompt trajectories."""
    if len(sequence_ranges) < 2:
        raise ValueError(
            "surrogate calibration needs at least two decoded prompt trajectories "
            "for a prompt-disjoint train/validation split"
        )
    order = torch.randperm(len(sequence_ranges), generator=generator)
    split = max(1, min(len(sequence_ranges) - 1, int(0.9 * len(sequence_ranges))))
    train_sequences, val_sequences = order[:split].tolist(), order[split:].tolist()

    def concatenate(items, sequence_ids):
        chunks = []
        for sequence_id in sequence_ids:
            start, stop = sequence_ranges[sequence_id]
            chunks.extend(x.reshape(-1, hidden_size) for x in items[start:stop])
        return torch.cat(chunks, dim=0).float()

    return (
        concatenate(original_items, train_sequences),
        concatenate(original_items, val_sequences),
        concatenate(quantized_items, train_sequences),
        concatenate(quantized_items, val_sequences),
        train_sequences,
        val_sequences,
    )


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


class ApproxCausalLMTrainer(GenericCausalLMTrainer):
    def collect_data(self, dataset: Dataset, beg_ind: int, end_ind: int, max_new_tokens: int):
        self.model = self.model.half()
        self._approx_sequence_ranges = {}
        for layer_idx in range(len(self.model.model.layers) - self.num_trainable_layers, len(self.model.model.layers)):
            attn = self.model.model.layers[layer_idx].self_attn
            attn.log_data = True
            self._approx_sequence_ranges[layer_idx] = []

        for ind in tqdm(range(beg_ind, end_ind)):
            sample = dataset[ind]
            text_cur = sample['prompt_prefix']
            inputs = self.tokenizer(text_cur, return_tensors="pt").input_ids.cuda()

            starts = {
                layer_idx: len(self.model.model.layers[layer_idx].self_attn.original_attn_embs)
                for layer_idx in self._approx_sequence_ranges
            }
            self.model.generate(inputs, max_new_tokens=max_new_tokens, early_stopping=True, use_cache=True)
            for layer_idx, start in starts.items():
                stop = len(self.model.model.layers[layer_idx].self_attn.original_attn_embs)
                if stop > start:
                    self._approx_sequence_ranges[layer_idx].append((start, stop))
        self._convert_dtypes_for_gradient_flow()

    def train_approx_models(self, arch: torch.nn.Module, params: dict[Any, Any], loss_type, n_epoch: int):

        for layer_idx in tqdm(range(len(self.model.model.layers) - self.num_trainable_layers, len(self.model.model.layers))):
            attn = self.model.model.layers[layer_idx].self_attn
            mlp_model = arch(**params)

            hidden_size = attn.head_dim * attn.num_heads

            sequence_ranges = getattr(self, "_approx_sequence_ranges", {}).get(layer_idx, [])
            (
                original_train,
                original_val,
                quantized_train,
                quantized_val,
                train_sequences,
                val_sequences,
            ) = prompt_disjoint_activation_split(
                attn.original_attn_embs,
                attn.quantized_attn_embs,
                sequence_ranges,
                hidden_size,
            )
            print(
                f"Layer {layer_idx}: {len(train_sequences)} calibration prompts, "
                f"{len(val_sequences)} validation prompts"
            )

            train_dataset = TensorDataset(original_train, quantized_train)
            val_dataset = TensorDataset(original_val, quantized_val)

            train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

            mlp_model = mlp_model.to(self.device)

            # LSQ initializes per-channel scale/offset Parameters from the first
            # activation batch.  Initialize before constructing AdamW so the
            # optimizer owns the final Parameter objects rather than the scalar
            # placeholders created in LSQPlusQuantizer.__init__.
            if len(original_train) == 0:
                raise ValueError("cannot initialize an approximator from an empty training split")
            with torch.no_grad():
                mlp_model(original_train[:1].to(self.device).float())

            optimizer = torch.optim.AdamW(mlp_model.parameters(), lr=1e-4)

            train_losses = []
            val_losses = []
            cur_loss = loss_type()

            for epoch in range(n_epoch):
                mlp_model.train()
                total_train_loss = 0
                train_bar = train_loader

                for x, y in train_bar:
                    x, y = x.to(self.device).float(), y.to(self.device).float()

                    optimizer.zero_grad()
                    pred = mlp_model(x)
                    loss = cur_loss(pred, y)
                    loss.backward()
                    optimizer.step()

                    total_train_loss += loss.item()

                avg_train_loss = total_train_loss / len(train_loader)
                train_losses.append(avg_train_loss)

                mlp_model.eval()
                
                total_val_loss = 0
                val_bar = val_loader

                with torch.no_grad():
                    for x, y in val_bar:
                        x, y = x.to(self.device), y.to(self.device)
                        pred = mlp_model(x)
                        loss = cur_loss(pred, y)
                        total_val_loss += loss.item()

                avg_val_loss = total_val_loss / len(val_loader)
                val_losses.append(avg_val_loss)
                print(avg_val_loss)


            mlp_model.eval()
            x_test, y_test = next(iter(val_loader))
            x_test, y_test = x_test[:32].to(self.device).float(), y_test[:32].to(self.device).float()
            
            with torch.no_grad():
                pred_test = mlp_model(x_test)
            
            mse = F.mse_loss(pred_test, y_test)
            mae = F.l1_loss(pred_test, y_test)
            cos_sim = F.cosine_similarity(pred_test, y_test, dim=-1).mean()
            
            print(f"\nTest Metrics:")
            print(f"MSE: {mse.item():.6f}")
            print(f"MAE: {mae.item():.6f}")
            print(f"Cosine Similarity: {cos_sim.item():.4f}")

            attn.log_data = False
            attn.quant_approx = freeze_surrogate_for_main_training(mlp_model.half())

            del attn.original_attn_embs
            del attn.quantized_attn_embs

            attn.original_attn_embs = []
            attn.quantized_attn_embs = []

        torch.cuda.empty_cache()
        gc.collect()

    def clear_approx(self):
        for layer_idx in tqdm(range(len(self.model.model.layers) - self.num_trainable_layers, len(self.model.model.layers))):
            attn = self.model.model.layers[layer_idx].self_attn
            attn.quant_approx = None
