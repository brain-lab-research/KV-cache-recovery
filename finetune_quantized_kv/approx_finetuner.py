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
        for layer_idx in range(len(self.model.model.layers) - self.num_trainable_layers, len(self.model.model.layers)):
            attn = self.model.model.layers[layer_idx].self_attn
            attn.log_data = True

        for ind in tqdm(range(beg_ind, end_ind)):
            sample = dataset[ind]
            text_cur = sample['prompt_prefix']
            inputs = self.tokenizer(text_cur, return_tensors="pt").input_ids.cuda()

            self.model.generate(inputs, max_new_tokens=max_new_tokens, early_stopping=True, use_cache=True)
        self._convert_dtypes_for_gradient_flow()

    def train_approx_models(self, arch: torch.nn.Module, params: dict[Any, Any], loss_type, n_epoch: int):

        for layer_idx in tqdm(range(len(self.model.model.layers) - self.num_trainable_layers, len(self.model.model.layers))):
            attn = self.model.model.layers[layer_idx].self_attn
            mlp_model = arch(**params)

            hidden_size = attn.head_dim * attn.num_heads

            original = torch.cat(
                list(map(lambda x: x.reshape(-1, hidden_size), attn.original_attn_embs)),
                dim=0
            )

            quantized = torch.cat(
                list(map(lambda x: x.reshape(-1, hidden_size), attn.quantized_attn_embs)),
                dim=0
            )

            original = original.view(-1, hidden_size).float()
            quantized = quantized.view(-1, hidden_size).float()

            split = int(0.9 * len(original))
            indices = torch.randperm(len(original))
            train_idx, val_idx = indices[:split], indices[split:]

            original_train, original_val = original[train_idx], original[val_idx]
            quantized_train, quantized_val = quantized[train_idx], quantized[val_idx]

            train_dataset = TensorDataset(original_train, quantized_train)
            val_dataset = TensorDataset(original_val, quantized_val)

            train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

            mlp_model = mlp_model.to(self.device)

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
            attn.quant_approx = mlp_model.half()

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
