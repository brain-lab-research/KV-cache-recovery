# Surrogate-Gradient Fine-Tuning for Post-Quantization KV Cache Recovery

Official implementation of the paper: **"Surrogate-Gradient Fine-Tuning for Post-Quantization KV Cache Recovery"**

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)

## Overview

This repository contains the official implementation of our KV cache quantization recovery framework. We propose a unified **surrogate-gradient view** that treats all recovery methods (STE, LoRA, MLP proxy, LSQ) as choices of a differentiable surrogate for a fixed deploy-time quantizer.

### Key Contributions

- **Unified Framework**: Expresses all recovery methods as fine-tuning through a differentiable surrogate
- **Theoretical Analysis**: Proves that **value fidelity does NOT guarantee gradient fidelity** (Propositions 2-3)
- **Two Surrogate Variants**: 
  - **LSQ Surrogate**: Learnable-scale quantize-dequantize with fixed masked-identity Jacobian
  - **MLP Proxy**: Free-form multilayer perceptron trained to match quantizer outputs
- **Backward Consistency Probe**: Quantifies gradient drift against a fixed reference (Definition 2, Proposition 4)
- **Comprehensive Evaluation**: Llama3/Qwen3 x KIVI/QJL x 2/4 bits x GSM8K/LongBench

### Main Findings

1. **Gradient access beats bypass**: Gradient-based recovery outperforms bypass methods by 2-3 points
2. **Jacobian control, not value matching**: LSQ tracks reference gradient (cosine 0.94-0.99), free proxy drifts (down to 0.70)
3. **Bit-width matters**: Learned surrogates gain up to 5.2 points over STE at 2 bits, negligible at 4 bits
4. **Task-agnostic calibration**: General corpus retains 81-91% of task-specific gain

---

## Repository Structure

```
kv-cache-recovery/
├── qjl_models/
│   ├── llama3_qjl.py
│   ├── llama3_qjl_collect_data_ste.py
│   ├── qwen3_qjl.py
│   ├── qwen3_qjl_collect_data.py
│   ├── qwen3_qjl_collect_data_ste.py
│   ├── qjl_kernel/
│   └── utils_qjl.py
├── kivi-models/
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
git clone https://github.com/yourusername/kv-cache-recovery.git
cd kv-cache-recovery
pip install -r requirements.txt
cd qjl_models && pip install -e . && cd ..
cd kivi-models && pip install -e . && cd ..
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
cd ../kivi-models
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
| Sequence Length | 4196 |
| GPUs | 8 |

---

## Results

### GSM8K Accuracy (4-bit)

| Method | Llama3+KIVI | Llama3+QJL | Qwen3+KIVI | Qwen3+QJL |
|--------|-------------|------------|------------|-----------|
| No Recovery | 60.3 | 60.5 | 72.6 | 72.9 |
| Simple Train | 71.8 | 72.1 | 82.0 | 82.3 |
| One Layer | 73.4 | 73.7 | 82.5 | 82.8 |
| LoRA | 74.2 | 74.5 | 83.1 | 83.4 |
| STE | 76.2 | 76.5 | 84.7 | 85.4 |
| **LSQ (ours)** | **76.8** | **77.1** | **86.4** | **86.3** |
| **MLP Proxy (ours)** | **77.0** | **77.4** | **86.8** | **86.6** |
| Full Precision | 77.8 | 77.8 | 87.2 | 87.2 |

### Backward Consistency (Cosine to Reference)

| Method | K Projection | V Projection |
|--------|--------------|--------------|
| LSQ (ours) | 0.945 - 0.989 | 0.863 - 0.978 |
| MLP Proxy (ours) | 0.919 - 0.980 | 0.754 - 0.789 |

---


---

## Citation

```bibtex
@article{molodtsov2025surrogate,
  title={Surrogate-Gradient Fine-Tuning for Post-Quantization KV Cache Recovery},
  author={Molodtsov, Gleb and Beznosikov, Aleksander and Vakhruchev, Vadim and 
          Bushkov, Nikolay and Moiseev, Stanislav and Popova, Anna and 
          Vakhruchev, Vadim},
  journal={arXiv preprint},
  year={2025},
  note={Under review}
}
```

---

## Acknowledgments

- [QJL](https://github.com/amirzandieh/QJL)
- [KIVI](https://github.com/jy-yuan/KIVI)
- [LSQ](https://arxiv.org/abs/1902.08153)
- [Magpie](https://arxiv.org/abs/2406.08464)

---

## License

MIT License

---

## Contact

- **Email**: pristmanabern@yandex.ru (Vadim Vakhruchev)
