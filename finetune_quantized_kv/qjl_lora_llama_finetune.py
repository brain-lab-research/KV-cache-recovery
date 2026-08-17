import os
import sys
import re
import time
from typing import Dict, Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from gsm8k_utils import GSM8KDataset, gsm8k_generation_eval
from common_utils import untie_weights
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

current_file = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file)
parent_dir = os.path.dirname(current_dir)
neighbor_dir = os.path.join(parent_dir, 'qjl_models')

if neighbor_dir not in sys.path:
    sys.path.insert(-1, neighbor_dir)

from datasets import load_dataset
from lora_finetuner import TrainingArgs, GenericCausalLMLoRATrainer
from llama3_qjl_collect_data import LlamaForCausalLM_QJL


if __name__ == "__main__":
    config = LlamaConfig.from_pretrained("unsloth/Llama-3.1-8B-Instruct")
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

    model = LlamaForCausalLM_QJL.from_pretrained(
        pretrained_model_name_or_path='unsloth/Llama-3.1-8B-Instruct',
        config=config,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
    ).cuda()

    model.eval()

    for layer_idx in range(len(model.model.layers)):
        attn = model.model.layers[layer_idx].self_attn
        attn.log_data = False

    untie_weights(model)

    enc = AutoTokenizer.from_pretrained(
        'unsloth/Llama-3.1-8B-Instruct',
        trust_remote_code=True
    )

    for layer_idx in range(len(model.model.layers)):
        attn = model.model.layers[layer_idx].self_attn
        attn.use_flash = False
        attn._attn_implementation = "sdpa"

    raw = load_dataset('gsm8k', 'main')
    train_hf = raw["train"]
    test_hf = raw["test"]

    train_ds = GSM8KDataset(train_hf.select(range(250)), enc, max_length=8192)
    eval_ds = GSM8KDataset(test_hf, enc, max_length=8192)
    calib_ds = GSM8KDataset(train_hf.select(range(1000, 1050)), enc, max_length=8192)

    num_trainable_layers = 4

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
        eval_samples=len(eval_ds),
        max_new_tokens=300,
        num_trainable_layers=num_trainable_layers,
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
    )

    trainer = GenericCausalLMLoRATrainer(model=model, tokenizer=enc, args=args)
    
    trainer.train(
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        train_collate_fn=train_ds.collate_fn,
        eval_collate_fn=eval_ds.collate_fn,
        generation_eval_fn=gsm8k_generation_eval,
    )
