# Gradient-Faithful Surrogates for KV-Cache Quantization Recovery

Official implementation of the paper: **"Gradient-Faithful Surrogates for KV-Cache Quantization Recovery"**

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

1. **Gradient access beats bypass**: at 4 bits the fitted surrogates gain 0.9-1.6 points over the *strongest* bypass baseline in each configuration (2.0-2.7 over the weakest, Simple Train), while STE alone gains 0.0-0.8 and never separates from a well-placed adapter
2. **Jacobian control, not value matching**: on V projections LSQ stays at cosine 0.863-0.978 to the reference gradient (relative deviation rho = 0.30-0.53), while the free proxy drifts to cosine 0.754-0.789 (rho = 0.70-0.83), i.e. 1.6-2.3x further from the reference in every configuration
3. **Bit-width matters**: at 2 bits the fitted surrogates gain up to 5.2 points over STE on Llama3 (MLP, N=16, KIVI); at 4 bits the gap never exceeds 1.7 points
4. **Task-agnostic calibration**: calibrating and fine-tuning on a general corpus (Magpie-Reasoning-150K) retains 81-91% of the task-specific gain
5. **Cost**: LSQ reaches the same 4-bit accuracy band as the MLP proxy at 21% less training time per epoch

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
| Sequence Length | 4196 |
| GPUs | 8 |

---

## Results

### GSM8K Accuracy (4-bit)

Mean and standard deviation over ten fine-tuning seeds; N = 4 tuned layers. Full precision is the unquantized model put through the identical fine-tuning recipe, so it is a matched reference and not the released checkpoint. Bold marks the best non-reference method in each configuration.

| Method | Llama3+KIVI | Llama3+QJL | Qwen3+KIVI | Qwen3+QJL |
|--------|-------------|------------|------------|-----------|
| No Recovery | 60.5 | 60.3 | 72.9 | 72.6 |
| Simple Train | 74.4 (1.2) | 74.2 (1.4) | 84.8 (1.3) | 84.3 (1.3) |
| One Layer | 75.4 (1.3) | 75.3 (1.2) | 85.2 (1.1) | 85.2 (1.2) |
| LoRA | 75.0 (1.0) | 75.5 (1.1) | 85.5 (1.3) | 85.4 (1.2) |
| STE | 76.2 (1.4) | 76.1 (1.3) | 85.7 (1.2) | 85.4 (1.4) |
| **LSQ (ours)** | 76.8 (1.1) | 76.8 (1.1) | 86.4 (1.5) | 86.3 (1.2) |
| **MLP Proxy (ours)** | **77.0** (1.2) | **76.9** (1.3) | **86.7** (1.2) | **86.5** (1.3) |
| Full Precision | 77.6 (1.3) | 77.6 (1.3) | 87.3 (1.2) | 87.3 (1.2) |

The within-group gaps (MLP / LSQ / STE) are smaller than the benchmark noise; no pairing inside the gradient-based group reaches significance. See Table 5 of the paper for the Welch p-values against the strongest bypass baseline.

### GSM8K Accuracy (2-bit, single runs)

At 2 bits recovery keeps improving up to N = 16 tuned layers, and the surrogate choice starts to matter.

| Model | Quantizer | No Recovery | STE (N=16) | LSQ (N=16) | MLP (N=16) |
|-------|-----------|-------------|------------|------------|------------|
| Llama3 | KIVI | 46.4 | 65.2 | 68.4 | 70.4 |
| Llama3 | QJL | 46.4 | 67.4 | 69.9 | 70.9 |
| Qwen3 | KIVI | 60.2 | 76.4 | 77.1 | 77.9 |
| Qwen3 | QJL | 60.2 | 77.6 | 76.8 | 78.2 |

### Backward Consistency (mean over the last four layers)

Cosine `c` to the STE reference gradient and relative deviation `rho = sqrt(1 + gamma^2 - 2*gamma*c)`; lower rho is closer to the reference.

| Method | K projection (c) | K projection (rho) | V projection (c) | V projection (rho) |
|--------|------------------|--------------------|------------------|--------------------|
| LSQ (ours) | 0.945 - 0.989 | 0.15 - 0.33 | 0.863 - 0.978 | 0.30 - 0.53 |
| MLP Proxy (ours) | 0.919 - 0.980 | 0.20 - 0.42 | 0.754 - 0.789 | 0.70 - 0.83 |

The two surrogates separate on the value path in every configuration and overlap on the key path.

### Training Cost (per epoch, N = 4, 4 bits, averaged over the four configurations)

| Simple Train | One Layer | LoRA | MLP | STE | LSQ | Full precision |
|--------------|-----------|------|-----|-----|-----|----------------|
| 44:21 | 39:52 | 32:27 | 59:22 | 49:44 | 47:07 | 41:12 |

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

- **Email**: pristmanabern@yandex.ru (Vadim Vakhrushev)
