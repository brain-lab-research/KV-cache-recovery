import os
import sys
import re
import time
from typing import Dict, Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Qwen3Config
from approx_finetuner import TrainingArgs, ApproxCausalLMTrainer
from gsm8k_utils import GSM8KDataset, gsm8k_generation_eval
from magpie_utils import MagpieReasoningDataset
from common_utils import untie_weights

current_file = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file)
parent_dir = os.path.dirname(current_dir)
neighbor_dir = os.path.join(parent_dir, 'qjl_models')

if neighbor_dir not in sys.path:
    sys.path.insert(-1, neighbor_dir)

from datasets import load_dataset
from qwen3_qjl_collect_data import Qwen3ForCausalLM_QJL

class CosineMLP(nn.Module):
    def __init__(self, hidden_size=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, x):
        x_norm = F.normalize(x, dim=-1)
        return x + self.net(x_norm)


if __name__ == "__main__":
    config = Qwen3Config.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    generator = torch.Generator(device=torch.device('cuda'))

    config.logits_to_keep = 1
    config.pretraining_tp = 1
    config._flash_attn_2_enabled = True

    config.key_quantization_bits = 256 * 4
    config.key_quantization_bits_initial_layers = 512 * 4
    config.initial_layers_count = 16

    config.outlier_count_general = 0
    config.outlier_count_initial_layers = 0

    config.value_quantization_bits = 4
    config.group_size = 32
    config.buffer_size = 64

    config.use_flash = False
    config.use_cache = True
    
    model = Qwen3ForCausalLM_QJL.from_pretrained(
        pretrained_model_name_or_path='Qwen/Qwen3-4B-Instruct-2507',
        config=config,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
    ).cuda()

    untie_weights(model)
 
    enc = AutoTokenizer.from_pretrained(
        'Qwen/Qwen3-4B-Instruct-2507',
        trust_remote_code=True
    )

    for layer_idx in range(len(model.model.layers)):
        attn = model.model.layers[layer_idx].self_attn
        attn.use_flash = False
        attn._attn_implementation = "sdpa"

    raw = load_dataset("Magpie-Align/Magpie-Reasoning-150K")
    train_hf = raw["train"]

    train_ds = MagpieReasoningDataset(train_hf.select(range(2000)), enc, max_length=8192)
    calib_ds = MagpieReasoningDataset(train_hf.select(range(2000, 2050)), enc, max_length=8192)

    raw = load_dataset('gsm8k', 'main')
    test_hf = raw["test"]
    eval_ds = GSM8KDataset(test_hf, enc, max_length=8192)

    args = TrainingArgs(
        learning_rate=1e-5,
        weight_decay=0.0,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=1,
        max_grad_norm=1.0,
        logging_steps=20,
        output_dir="./qjl_finetuned",
        save_total_limit=2,
        warmup_steps=0,
        num_trainable_layers=4,
        train_lm_head=True,
        train_norm=True,
        eval_samples=len(eval_ds),
        max_new_tokens=500
    )
    trainer = ApproxCausalLMTrainer(model=model, tokenizer=enc, args=args)
    
    trainer.collect_data(dataset=calib_ds, beg_ind=0, end_ind=len(calib_ds), max_new_tokens=300)

    mse_loss = nn.MSELoss

    trainer.train_approx_models(
        arch=CosineMLP,
        params={'hidden_size': 4096},
        loss_type=mse_loss,
        n_epoch=100
    )   
    num_trainable_layers = 4

    for layer_idx in range(len(model.model.layers) - num_trainable_layers, len(model.model.layers)):
        attn = model.model.layers[layer_idx].self_attn
        check_attn = checkpoint.model.layers[layer_idx].self_attn
        attn.quant_approx = check_attn.quant_approx

    model.half()
    trainer._convert_dtypes_for_gradient_flow()

    trainer.train(
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        train_collate_fn=train_ds.collate_fn,
        eval_collate_fn=eval_ds.collate_fn,
        generation_eval_fn=gsm8k_generation_eval,
    )
    trainer.clear_approx()
    model.save_pretrained('kivi_qwen3_finetuned_final')
    enc.save_pretrained('kivi_qwen3_finetuned_final')
