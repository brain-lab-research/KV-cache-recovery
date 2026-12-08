# Gradient-Faithful Surrogates for KV-Cache Quantization Recovery

Official implementation of the paper: **"Gradient-Faithful Surrogates for KV-Cache Quantization Recovery"**

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)

## Overview

This repository contains the official implementation of our KV cache quantization recovery framework. We propose a unified **surrogate-gradient view** that treats all recovery methods (STE, LoRA, MLP proxy, LSQ) as choices of a differentiable surrogate for a fixed deploy-time quantizer.

---

## Repository Structure

```
KV-cache-recovery/
├── qjl_models/
│   ├── llama3_qjl.py
│   ├── llama3_qjl_collect_data_ste.py
│   ├── qwen3_qjl.py
│   ├── qwen3_qjl_collect_data.py
│   ├── qwen3_qjl_collect_data_ste.py
│   ├── qjl_kernel/
│   └── utils_qjl.py
├── kivi_models/
│   ├── llama3_kivi_collect_data.py
│   ├── llama3_kivi_collect_data_ste.py
│   ├── qwen3_kivi.py
│   ├── qwen3_kivi_collect_data.py
│   ├── qwen3_kivi_collect_data_ste.py
│   └── quant/
├── finetune_quantized_kv/
│   ├── approx_finetuner.py
│   ├── lora_finetuner.py
│   ├── simple_finetuner.py
│   ├── common_utils.py
│   ├── gsm8k_utils.py
│   ├── longbench_utils.py
│   ├── magpie_utils.py
│   ├── process_longbench_ex.ipynb
│   ├── kivi_lsq_llama_finetune.py
│   ├── kivi_lsq_qwen3_finetune.py
│   ├── qjl_lsq_llama_finetune.py
│   ├── qjl_lsq_qwen3_finetune.py
│   ├── kivi_linear_llama_finetune.py
│   ├── kivi_linear_qwen3_finetune.py
│   ├── qjl_linear_llama_finetune.py
│   ├── qjl_linear_qwen3_finetune.py
│   ├── kivi_ste_llama_finetune.py
│   ├── kivi_ste_qwen3_finetune.py
│   ├── qjl_ste_llama_finetune.py
│   ├── qjl_ste_qwen3_finetune.py
│   ├── kivi_lora_llama_finetune.py
│   ├── qjl_lora_llama_finetune.py
│   ├── kivi_lsq_llama_fidelity.py
│   ├── kivi_lsq_qwen3_fidelity.py
│   ├── qjl_lsq_llama_fidelity.py
│   ├── qjl_lsq_qwen3_fidelity.py
│   ├── kivi_linear_llama_fidelity.py
│   ├── kivi_linear_qwen3_fidelity.py
│   ├── qjl_linear_llama_fidelity.py
│   ├── qjl_linear_qwen3_fidelity.py
│   ├── kivi_lsq_llama_finetune_magpie.py
│   ├── qjl_lsq_llama_finetune_magpie.py
│   ├── kivi_linear_llama_finetune_magpie.py
│   └── qjl_linear_llama_finetune_magpie.py
├── requirements.txt
└── README.md
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/brain-lab-research/KV-cache-recovery.git
cd KV-cache-recovery
pip install -r requirements.txt
cd qjl_models && pip install -e . && cd ..
cd kivi_models && pip install -e . && cd ..
```

---

## Reproducing Experiments

### 1. Data Collection (Surrogate Calibration)

```bash
# QJL quantizer
cd qjl_models
python llama3_qjl_collect_data.py
python qwen3_qjl_collect_data.py

# KIVI quantizer
cd ../kivi_models
python llama3_kivi_collect_data.py
python qwen3_kivi_collect_data.py
```

### 2. Main Experiments (4-bit, N=4 layers)

```bash
cd ../finetune_quantized_kv

# Our methods - LSQ surrogate
python kivi_lsq_llama_finetune.py
python qjl_lsq_llama_finetune.py
python kivi_lsq_qwen3_finetune.py
python qjl_lsq_qwen3_finetune.py

# Our methods - MLP proxy (free-form)
python kivi_linear_llama_finetune.py
python qjl_linear_llama_finetune.py
python kivi_linear_qwen3_finetune.py
python qjl_linear_qwen3_finetune.py

# Baselines - STE
python kivi_ste_llama_finetune.py
python qjl_ste_llama_finetune.py
python kivi_ste_qwen3_finetune.py
python qjl_ste_qwen3_finetune.py

# Baselines - LoRA
python kivi_lora_llama_finetune.py
python qjl_lora_llama_finetune.py

# Baselines - Simple training
python simple_finetuner.py
```

### 3. Layer & Bit-Width Ablations

```bash
# Vary number of tuned layers (N=1,4,8,16,all) and bit-width (2,4)
# All parameters can be tuned in script configs
python kivi_lsq_llama_finetune.py 
python kivi_ste_llama_finetune.py 
python kivi_lsq_llama_finetune.py 
python kivi_linear_llama_finetune.py 
```

### 4. Backward Consistency Measurement

```bash
# LSQ fidelity
python kivi_lsq_llama_fidelity.py
python kivi_lsq_qwen3_fidelity.py
python qjl_lsq_llama_fidelity.py
python qjl_lsq_qwen3_fidelity.py

# MLP proxy fidelity
python kivi_linear_llama_fidelity.py
python kivi_linear_qwen3_fidelity.py
python qjl_linear_llama_fidelity.py
python qjl_linear_qwen3_fidelity.py
```

### 5. Task-Agnostic Calibration (Magpie)

```bash
# LSQ surrogate
python kivi_lsq_llama_finetune_magpie.py
python qjl_lsq_llama_finetune_magpie.py

# MLP proxy
python kivi_linear_llama_finetune_magpie.py
python qjl_linear_llama_finetune_magpie.py
```

### 6. LongBench Evaluation

```bash
jupyter notebook process_longbench_ex.ipynb
```

The notebook contains all necessary code for LongBench evaluation with LLM-as-judge.

---

## Configuration


### Training Parameters

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| LR Schedule | LinearLR with 1024 warmup steps |
| Epochs | 1 |
| Batch Size | 8 |
| Sequence Length | 4096 |
| GPUs | 8 |

---

### Released Checkpoints

Recovered weights of the best method in each configuration (MLP proxy, 4 bits, N = 4):

| Model | Quantizer | Hugging Face Repository |
|-------|-----------|-------------------------|
| Llama3 | KIVI | `brain-lab/kivi-llama-gradient-faithful` |
| Llama3 | QJL | `brain-lab/qjl-llama-gradient-faithful` |
| Qwen3 | KIVI | `brain-lab/kivi-qwen3-gradient-faithful` |
| Qwen3 | QJL | `brain-lab/qjl-qwen3-gradient-faithful` |

---


---

## Citation

```bibtex
@article{vakhrushev2026gradient,
  title={Gradient-Faithful Surrogates for {KV}-Cache Quantization Recovery},
  author={Vakhrushev, Vadim and Molodtsov, Gleb and Bushkov, Nikolay and
          Moiseev, Stanislav and Popova, Nina and Beznosikov, Aleksandr},
  year={2026},
  note={Preprint, under review at IEEE Access}
}
```

---

## License

MIT License

---

## Contact

- **Email**: pristmanabern@yandex.ru (Vadim Vakhrushev)


## Supplementary notebooks

The analyses and saved results are available in [supplementary_notebooks](finetune_quantized_kv/supplementary_notebooks/README.md).
