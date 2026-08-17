import os
import sys
import re
import time
from typing import Dict, Any, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from approx_finetuner import TrainingArgs, ApproxCausalLMTrainer
from tqdm import tqdm
import json
from gsm8k_utils import GSM8KDataset, gsm8k_generation_eval
from common_utils import untie_weights

current_file = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file)
parent_dir = os.path.dirname(current_dir)
neighbor_dir = os.path.join(parent_dir, 'qjl_models')

if neighbor_dir not in sys.path:
    sys.path.insert(-1, neighbor_dir)

from datasets import load_dataset
from llama3_qjl_collect_data import LlamaForCausalLM_QJL
from llama3_qjl_collect_data_ste import LlamaForCausalLM_QJL as LlamaForCausalLM_QJL_STE


class LSQPlusQuantizer(nn.Module):

    def __init__(
        self,
        n_bits: int = 8,
        per_channel: bool = False,
        ch_axis: int = -1,
        init_scale: float = 0.02,
    ):
        super().__init__()

        self.n_bits = n_bits
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.init_scale_value = init_scale

        self.Qn = -(2 ** (n_bits - 1))
        self.Qp = 2 ** (n_bits - 1) - 1

        self.scale_param = nn.Parameter(torch.tensor(0.0))
        self.zp_param = nn.Parameter(torch.tensor(0.0))

        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("ch_dim_size", torch.tensor(0, dtype=torch.long))

        self._scale_hook_registered = False

    @torch.no_grad()
    def _init_from_x(self, x: torch.Tensor):
        device = x.device
        dtype = x.dtype

        ch_axis = self.ch_axis if self.ch_axis >= 0 else x.ndim + self.ch_axis

        if self.per_channel:
            C = x.shape[ch_axis]
            self.ch_dim_size.data = torch.tensor(C, dtype=torch.long, device=device)

            scale_param = torch.zeros(C, device=device, dtype=dtype)
            zp_param = torch.zeros(C, device=device, dtype=dtype)

            x_perm = x.transpose(ch_axis, -1)
            x_flat = x_perm.reshape(-1, C)
            x_min = x_flat.min(dim=0)[0]
            x_max = x_flat.max(dim=0)[0]

            rng = (x_max - x_min).clamp(min=1e-5)
            scale_init = rng / (self.Qp - self.Qn)

            scale_init = torch.where(
                rng > 1e-5,
                scale_init,
                torch.full_like(scale_init, self.init_scale_value),
            )

            zp_init = (-x_min / scale_init + self.Qn).clamp(self.Qn, self.Qp)

            scale_param.copy_(torch.log(torch.exp(scale_init) - 1.0))
            zp_param.copy_(zp_init)

            self.scale_param = nn.Parameter(scale_param)
            self.zp_param = nn.Parameter(zp_param)

        else:
            self.ch_dim_size.data = torch.tensor(1, dtype=torch.long, device=device)

            x_min = x.min()
            x_max = x.max()
            rng = (x_max - x_min).clamp(min=1e-5)
            scale_init = rng / (self.Qp - self.Qn)
            if rng <= 1e-5:
                scale_init = torch.tensor(self.init_scale_value, device=device, dtype=dtype)

            zp_init = (-x_min / scale_init + self.Qn).clamp(self.Qn, self.Qp)

            scale_param = torch.log(torch.exp(scale_init) - 1.0)
            zp_param = zp_init.to(dtype)

            self.scale_param = nn.Parameter(scale_param.to(device=device, dtype=dtype))
            self.zp_param = nn.Parameter(zp_param.to(device=device, dtype=dtype))

        self.initialized.data = torch.tensor(True, dtype=torch.bool, device=device)

    def _get_scale_zp(self, x: torch.Tensor):
        if (not self.initialized.item()) or (self.per_channel and self.ch_dim_size.item() == 0):
            self._init_from_x(x)

        scale = F.softplus(self.scale_param)
        zp = self.zp_param

        if self.per_channel:
            ch_axis = self.ch_axis if self.ch_axis >= 0 else x.ndim + self.ch_axis
            shape = [1] * x.ndim
            shape[ch_axis] = -1
            scale = scale.view(shape)
            zp = zp.view(shape)

        return scale, zp

    def _register_scale_hook_if_needed(self, x: torch.Tensor, scale: torch.Tensor):
        if self._scale_hook_registered or (not self.scale_param.requires_grad):
            return

        if self.per_channel:
            C = self.ch_dim_size.item()
            N_total = x.numel()
            N = N_total / max(C, 1)
        else:
            N = x.numel()

        g = 1.0 / math.sqrt(N * self.Qp)

        def scale_grad_hook(grad):
            return grad * g

        self.scale_param.register_hook(scale_grad_hook)
        self._scale_hook_registered = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale, zp = self._get_scale_zp(x)

        self._register_scale_hook_if_needed(x, scale)

        x_scaled = x / scale + zp
        x_clamped = x_scaled.clamp(self.Qn, self.Qp)
        x_rounded = torch.round(x_clamped)

        x_q = x_scaled + (x_rounded - x_scaled).detach()

        x_hat = (x_q - zp) * scale

        return x_hat


class AttnOutputApproxLSQ(nn.Module):
    def __init__(self, dim: int = 4096, hidden_dim: int = 1024, n_bits: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.SiLU()
        self.lsq = LSQPlusQuantizer(n_bits=n_bits, per_channel=True, ch_axis=-1)
        self.out_proj = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1)
        h = self.in_proj(x_norm)
        h = self.act(h)
        h_q = self.lsq(x_norm).to(h.dtype)
        out = self.out_proj(h_q)

        return x + h_q


class CrossModelGradientFidelityMeasurer:

    def __init__(self, model_approx, model_ste, tokenizer, 
                 approx_layer_indices=None, max_length=1024, num_trainable_layers=None):
        self.model_approx = model_approx
        self.model_ste = model_ste
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = next(model_approx.parameters()).device

        total_layers = len(model_approx.model.layers)

        if approx_layer_indices is not None:
            self.approx_layers = approx_layer_indices
        else:
            approx_layers = []
            for i in range(total_layers):
                attn = model_approx.model.layers[i].self_attn
                if hasattr(attn, 'quant_approx') and attn.quant_approx is not None:
                    approx_layers.append(i)
            if num_trainable_layers is not None:
                approx_layers = [i for i in approx_layers if i >= total_layers - num_trainable_layers]
            self.approx_layers = approx_layers

        print(f"Found {len(self.approx_layers)} layers with approximators")
        print(f"Indices: {self.approx_layers}")

        self.target_layers = [idx - 1 for idx in self.approx_layers if idx > 0]
        self.target_to_approx = {idx - 1: idx for idx in self.approx_layers if idx > 0}
        print(f"Will measure grad_output of o_proj for layers: {self.target_layers}")

    def prepare_batch(self, sample):
        text = sample.get('full_text', '')
        inputs = self.tokenizer(
            text, return_tensors='pt', padding='max_length',
            truncation=True, max_length=self.max_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        labels = inputs['input_ids'].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        inputs['labels'] = labels
        return inputs
        

    def _unfreeze_target_layers(self, model):
        for target_layer in self.target_layers:
            o_proj = model.model.layers[target_layer].self_attn.o_proj
            for param in o_proj.parameters():
                param.requires_grad = True
            print(f"Unfroze o_proj of layer {target_layer}")
        

    def _get_o_proj_grad_output(self, model, batch, verbose=False):
        self._unfreeze_target_layers(model)

        saved_grad_outputs = {}
        handles = []

        def backward_hook(module, grad_input, grad_output, layer_idx):
            if grad_output is not None and len(grad_output) > 0:
                if grad_output[0] is not None:
                    saved_grad_outputs[layer_idx] = grad_output[0].detach().clone()

        for target_layer in self.target_layers:
            o_proj = model.model.layers[target_layer].self_attn.o_proj
            handle = o_proj.register_full_backward_hook(
                lambda m, grad_in, grad_out, idx=target_layer: backward_hook(m, grad_in, grad_out, idx)
            )
            handles.append(handle)

        model.zero_grad()
        model.train()

        loss = model(**batch).loss
        if not torch.isfinite(loss):
            print("Loss NaN/Inf")
            for h in handles:
                h.remove()
            return {}

        loss.backward()

        for h in handles:
            h.remove()

        result = {}
        for target_layer in self.target_layers:
            if target_layer in saved_grad_outputs:
                grad = saved_grad_outputs[target_layer].flatten()
                result[target_layer] = grad.clone()
                if verbose:
                    print(f"Layer {target_layer} (approx {self.target_to_approx.get(target_layer, '?')}): grad_output norm = {grad.norm().item():.6f}")
            else:
                print(f"Warning: Layer {target_layer}: grad_output not received")

        model.zero_grad()
        return result

    def measure_fidelity(self, dataset, num_batches=10, verbose=True):
        print("\n" + "="*70)
        print("MEASURING FIDELITY (o_proj grad_output of previous layers)")
        print("   Comparison: model_approx (MLP) vs model_ste (STE)")
        print("="*70)

        approx_grads = []
        ste_grads = []

        for idx in tqdm(range(min(num_batches, len(dataset))), desc="Batches"):
            batch = self.prepare_batch(dataset[idx])

            ag = self._get_o_proj_grad_output(self.model_approx, batch, verbose=False)
            approx_grads.append(ag)

            sg = self._get_o_proj_grad_output(self.model_ste, batch, verbose=False)
            ste_grads.append(sg)

        def aggregate(grad_list):
            if not grad_list:
                return {}
            all_layers = set().union(*[g.keys() for g in grad_list])
            agg = {}
            for layer_idx in all_layers:
                grads = [g[layer_idx] for g in grad_list if layer_idx in g and g[layer_idx] is not None]
                if grads:
                    agg[layer_idx] = torch.stack(grads).mean(dim=0)
            return agg

        approx_agg = aggregate(approx_grads)
        ste_agg = aggregate(ste_grads)

        common = set(approx_agg.keys()) & set(ste_agg.keys())
        if not common:
            print("No common layers")
            return {"error": "no common"}

        results = {}

        for target_layer in sorted(common):
            g_ap = approx_agg[target_layer]
            g_st = ste_agg[target_layer]

            norm_ap = torch.norm(g_ap)
            norm_st = torch.norm(g_st)

            if norm_st < 1e-8 or norm_ap < 1e-8:
                cos = 0.0
                delta = 1.0
                ratio = 0.0
            else:
                cos = F.cosine_similarity(g_ap.unsqueeze(0), g_st.unsqueeze(0)).item()
                delta = torch.norm(g_ap - g_st) / norm_st
                ratio = norm_ap / norm_st

            approx_layer = self.target_to_approx.get(target_layer, target_layer)
            results[f"cos_layer_{target_layer}"] = cos
            results[f"delta_layer_{target_layer}"] = delta.item()
            results[f"norm_ratio_layer_{target_layer}"] = ratio.item()

            print(f"\nTarget o_proj layer {target_layer} (approx layer {approx_layer}):")
            print(f"  cos = {cos:.6f}")
            print(f"  delta   = {delta:.6f}")
            print(f"  ratio = {ratio:.4f}")

        cos_vals = [results[f"cos_layer_{l}"] for l in sorted(common) if f"cos_layer_{l}" in results]
        delta_vals = [results[f"delta_layer_{l}"] for l in sorted(common) if f"delta_layer_{l}" in results]
        ratio_vals = [results[f"norm_ratio_layer_{l}"] for l in sorted(common) if f"norm_ratio_layer_{l}" in results]

        if cos_vals:
            results["cos_overall"] = sum(cos_vals) / len(cos_vals)
            results["delta_overall"] = sum(delta_vals) / len(delta_vals)
            results["norm_ratio_overall"] = sum(ratio_vals) / len(ratio_vals)
        else:
            results["cos_overall"] = 0.0
            results["delta_overall"] = 1.0
            results["norm_ratio_overall"] = 0.0

        print(f"\nSUMMARY (mean over layers):")
        print(f"  cos_overall = {results['cos_overall']:.6f}")
        print(f"  delta_overall = {results['delta_overall']:.6f}")
        print(f"  norm_ratio_overall = {results['norm_ratio_overall']:.4f}")

        results['num_batches'] = num_batches
        results['target_layers'] = list(common)
        results['method'] = 'o_proj_grad_output_prev_layers_cross_model'

        return results


def measure_fidelity_between_models(model_approx, model_ste, calib_ds, tokenizer, 
                                    num_trainable_layers=4, num_batches=10):
    measurer = CrossModelGradientFidelityMeasurer(
        model_approx=model_approx,
        model_ste=model_ste,
        tokenizer=tokenizer,
        approx_layer_indices=None,
        max_length=1024,
        num_trainable_layers=num_trainable_layers
    )
    return measurer.measure_fidelity(calib_ds, num_batches)


class CrossModelKVGradientFidelityMeasurer:

    def __init__(self, model_approx, model_ste, tokenizer, 
                 approx_layer_indices=None, max_length=1024, num_trainable_layers=None):
        self.model_approx = model_approx
        self.model_ste = model_ste
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = next(model_approx.parameters()).device

        total_layers = len(model_approx.model.layers)

        if approx_layer_indices is not None:
            self.approx_layers = approx_layer_indices
        else:
            approx_layers = []
            for i in range(total_layers):
                attn = model_approx.model.layers[i].self_attn
                if hasattr(attn, 'quant_approx') and attn.quant_approx is not None:
                    approx_layers.append(i)
            if num_trainable_layers is not None:
                approx_layers = [i for i in approx_layers if i >= total_layers - num_trainable_layers]
            self.approx_layers = approx_layers

        print(f"Found {len(self.approx_layers)} layers with approximators")
        print(f"Indices: {self.approx_layers}")
        print(f"Will measure gradients for k_proj and v_proj of these layers")

    def _unfreeze_kv_layers(self, model):
        for layer_idx in self.approx_layers:
            attn = model.model.layers[layer_idx].self_attn
            for param in attn.k_proj.parameters():
                param.requires_grad = True
            for param in attn.v_proj.parameters():
                param.requires_grad = True
            print(f"Unfroze k_proj and v_proj of layer {layer_idx}")

    def prepare_batch(self, sample):
        text = sample.get('full_text', '')
        inputs = self.tokenizer(
            text, return_tensors='pt', padding='max_length',
            truncation=True, max_length=self.max_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        labels = inputs['input_ids'].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        inputs['labels'] = labels
        return inputs

    def _get_kv_weight_gradients(self, model, batch, verbose=False):
        self._unfreeze_kv_layers(model)
        
        model.zero_grad()
        model.train()

        loss = model(**batch).loss
        if not torch.isfinite(loss):
            print("Warning: Loss NaN/Inf")
            return {}

        loss.backward()

        result = {}
        for layer_idx in self.approx_layers:
            attn = model.model.layers[layer_idx].self_attn
            grads = {}
            
            if attn.k_proj.weight.grad is not None:
                grads['k_proj'] = attn.k_proj.weight.grad.clone().flatten()
            else:
                print(f"Warning: Layer {layer_idx}: k_proj.weight.grad is None")
                
            if attn.v_proj.weight.grad is not None:
                grads['v_proj'] = attn.v_proj.weight.grad.clone().flatten()
            else:
                print(f"Warning: Layer {layer_idx}: v_proj.weight.grad is None")
            
            if grads:
                result[layer_idx] = grads
                if verbose:
                    print(f"Layer {layer_idx}:")
                    if 'k_proj' in grads:
                        print(f"  k_proj grad norm = {grads['k_proj'].norm().item():.6f}")
                    if 'v_proj' in grads:
                        print(f"  v_proj grad norm = {grads['v_proj'].norm().item():.6f}")

        model.zero_grad()
        return result

    def measure_fidelity(self, dataset, num_batches=10, verbose=True):
        print("\n" + "="*70)
        print("MEASURING FIDELITY (K_PROJ AND V_PROJ GRADIENTS)")
        print("   Comparison: model_approx (MLP) vs model_ste (STE)")
        print("="*70)

        approx_grads = []
        ste_grads = []

        for idx in tqdm(range(min(num_batches, len(dataset))), desc="Batches"):
            batch = self.prepare_batch(dataset[idx])

            ag = self._get_kv_weight_gradients(self.model_approx, batch, verbose=False)
            approx_grads.append(ag)

            sg = self._get_kv_weight_gradients(self.model_ste, batch, verbose=False)
            ste_grads.append(sg)

        def aggregate_kv(grad_list):
            if not grad_list:
                return {}, {}
            
            all_layers = set()
            for g in grad_list:
                all_layers.update(g.keys())
            
            agg_k = {}
            agg_v = {}
            for layer_idx in all_layers:
                k_grads = [g[layer_idx]['k_proj'] for g in grad_list 
                          if layer_idx in g and 'k_proj' in g[layer_idx]]
                v_grads = [g[layer_idx]['v_proj'] for g in grad_list 
                          if layer_idx in g and 'v_proj' in g[layer_idx]]
                if k_grads:
                    agg_k[layer_idx] = torch.stack(k_grads).mean(dim=0)
                if v_grads:
                    agg_v[layer_idx] = torch.stack(v_grads).mean(dim=0)
            return agg_k, agg_v

        approx_k, approx_v = aggregate_kv(approx_grads)
        ste_k, ste_v = aggregate_kv(ste_grads)

        results = {}

        common_k = set(approx_k.keys()) & set(ste_k.keys())
        if common_k:
            print("\nK_PROJ:")
            for layer_idx in sorted(common_k):
                g_ap = approx_k[layer_idx]
                g_st = ste_k[layer_idx]
                
                norm_ap = torch.norm(g_ap)
                norm_st = torch.norm(g_st)
                
                if norm_st < 1e-8 or norm_ap < 1e-8:
                    cos, delta, ratio = 0.0, 1.0, 0.0
                else:
                    cos = F.cosine_similarity(g_ap.unsqueeze(0), g_st.unsqueeze(0)).item()
                    delta = torch.norm(g_ap - g_st) / norm_st
                    ratio = norm_ap / norm_st
                
                results[f"cos_k_layer_{layer_idx}"] = cos
                results[f"delta_k_layer_{layer_idx}"] = delta.item()
                results[f"ratio_k_layer_{layer_idx}"] = ratio.item()
                
                print(f"  Layer {layer_idx}: cos={cos:.6f}, delta={delta:.6f}, ratio={ratio:.4f}")

        common_v = set(approx_v.keys()) & set(ste_v.keys())
        if common_v:
            print("\nV_PROJ:")
            for layer_idx in sorted(common_v):
                g_ap = approx_v[layer_idx]
                g_st = ste_v[layer_idx]
                
                norm_ap = torch.norm(g_ap)
                norm_st = torch.norm(g_st)
                
                if norm_st < 1e-8 or norm_ap < 1e-8:
                    cos, delta, ratio = 0.0, 1.0, 0.0
                else:
                    cos = F.cosine_similarity(g_ap.unsqueeze(0), g_st.unsqueeze(0)).item()
                    delta = torch.norm(g_ap - g_st) / norm_st
                    ratio = norm_ap / norm_st
                
                results[f"cos_v_layer_{layer_idx}"] = cos
                results[f"delta_v_layer_{layer_idx}"] = delta.item()
                results[f"ratio_v_layer_{layer_idx}"] = ratio.item()
                
                print(f"  Layer {layer_idx}: cos={cos:.6f}, delta={delta:.6f}, ratio={ratio:.4f}")

        cos_k_vals = [results[f"cos_k_layer_{l}"] for l in sorted(common_k) if f"cos_k_layer_{l}" in results]
        cos_v_vals = [results[f"cos_v_layer_{l}"] for l in sorted(common_v) if f"cos_v_layer_{l}" in results]
        
        if cos_k_vals:
            results["cos_k_overall"] = sum(cos_k_vals) / len(cos_k_vals)
        if cos_v_vals:
            results["cos_v_overall"] = sum(cos_v_vals) / len(cos_v_vals)
        if cos_k_vals and cos_v_vals:
            results["cos_overall"] = (results["cos_k_overall"] + results["cos_v_overall"]) / 2

        print(f"\nSUMMARY:")
        if "cos_k_overall" in results:
            print(f"  cos_k_overall = {results['cos_k_overall']:.6f}")
        if "cos_v_overall" in results:
            print(f"  cos_v_overall = {results['cos_v_overall']:.6f}")
        if "cos_overall" in results:
            print(f"  cos_overall = {results['cos_overall']:.6f}")

        results['num_batches'] = num_batches
        results['approx_layers'] = self.approx_layers
        results['method'] = 'kv_proj_weight_gradients'

        return results


def measure_kv_fidelity_between_models(model_approx, model_ste, calib_ds, tokenizer, 
                                       num_trainable_layers=4, num_batches=10):
    measurer = CrossModelKVGradientFidelityMeasurer(
        model_approx=model_approx,
        model_ste=model_ste,
        tokenizer=tokenizer,
        approx_layer_indices=None,
        max_length=1024,
        num_trainable_layers=num_trainable_layers
    )
    return measurer.measure_fidelity(calib_ds, num_batches)


def test_fd_vs_autograd(model, tokenizer, dataset, 
                        num_batches=1, n_directions=64, mu=1e-3):
    for layer_idx in range(len(model.model.layers)):
        attn = model.model.layers[layer_idx].self_attn
        attn.use_quantization = False
        attn.use_approx = False
        attn.use_approx_quant = False
        attn.quant_approx = None
        attn.approx_net = None

    sample = dataset[0]
    inputs = tokenizer(
        sample['full_text'],
        return_tensors='pt',
        padding='max_length',
        truncation=True,
        max_length=1024,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    labels = inputs['input_ids'].clone()
    pad_id = tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100
    inputs['labels'] = labels

    results = {}

    for layer_idx in range(32, 36):
        attn = model.model.layers[layer_idx].self_attn
        o_proj = attn.o_proj
        
        saved_input = []
        saved_output = []

        def forward_hook(module, fea_in, fea_out):
            saved_input.append(fea_in[0].detach())
            saved_output.append(fea_out.detach())

        hook_handle = o_proj.register_forward_hook(forward_hook)
        
        model.zero_grad()
        loss = model(**inputs).loss
        loss.backward()
        grad_auto = o_proj.weight.grad.clone()
        model.zero_grad()
        hook_handle.remove()

        X = saved_input[0]
        Y = saved_output[0]

        Y_h = Y.clone().requires_grad_(True)
        
        def forward_replace_hook(module, fea_in, fea_out):
            return Y_h

        hook_replace = o_proj.register_forward_hook(forward_replace_hook)
        loss_h = model(**inputs).loss
        loss_h.backward()
        grad_Y_exact = Y_h.grad.clone()
        hook_replace.remove()
        model.zero_grad()

        hook_replace = o_proj.register_forward_hook(forward_replace_hook)
        loss_h = model(**inputs).loss
        loss_h.backward()
        grad_Y_exact = Y_h.grad.clone()
        hook_replace.remove()
        model.zero_grad()

        X_flat = X.view(-1, X.shape[-1])
        grad_Y_flat = grad_Y_exact.view(-1, Y.shape[-1])
        
        grad_fd_style = torch.matmul(grad_Y_flat.t(), X_flat)

        grad_auto_f = grad_auto.flatten()
        grad_fd_f = grad_fd_style.flatten()
        
        cos = F.cosine_similarity(grad_auto_f.unsqueeze(0), grad_fd_f.unsqueeze(0)).item()
        ratio = (torch.norm(grad_fd_f) / torch.norm(grad_auto_f)).item()

        print(f"Layer {layer_idx}: cos={cos:.6f}, ratio={ratio:.4f}")
        results[layer_idx] = {'cos': cos, 'ratio': ratio}

    return results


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

    model_ste = LlamaForCausalLM_QJL_STE.from_pretrained(
        pretrained_model_name_or_path='unsloth/Llama-3.1-8B-Instruct',
        config=config,
        low_cpu_mem_usage=True, 
        torch_dtype=torch.float16,
    ).cuda()
    
    model_ste.eval()
    
    for layer_idx in range(len(model_ste.model.layers)):
        attn = model_ste.model.layers[layer_idx].self_attn
        attn.training_mode = 'ft_with_clip'
        attn.use_flash = False
        attn._attn_implementation = "sdpa"
    
    untie_weights(model_ste)
    
    enc = AutoTokenizer.from_pretrained(
        'unsloth/Llama-3.1-8B-Instruct',
        trust_remote_code=True
    )

    model_approx = LlamaForCausalLM_QJL.from_pretrained(
        pretrained_model_name_or_path='unsloth/Llama-3.1-8B-Instruct',
        config=config,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
    ).cuda()
    
    for layer_idx in range(len(model_ste.model.layers)):
        attn = model_approx.model.layers[layer_idx].self_attn
        attn.use_flash = False
        attn._attn_implementation = "sdpa"

    untie_weights(model_approx)
    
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
        num_trainable_layers=num_trainable_layers,
        train_lm_head=True,
        train_norm=True,
        eval_samples=len(eval_ds),
        max_new_tokens=300
    )
       
    mse_loss = nn.MSELoss

    trainer = ApproxCausalLMTrainer(model=model_approx, tokenizer=enc, args=args)
    trainer.collect_data(dataset=calib_ds, beg_ind=0, end_ind=len(calib_ds), max_new_tokens=300)

    trainer.train_approx_models(
        arch=AttnOutputApproxLSQ,
        params={'dim': 4096},
        loss_type=mse_loss,
        n_epoch=100
    )
    model_approx.half()

    print("\n" + "="*70)
    print("MEASURING GRADIENT FIDELITY")
    print("="*70)

    results = measure_kv_fidelity_between_models(
        model_approx=model_approx,
        model_ste=model_ste,
        calib_ds=calib_ds,
        tokenizer=enc,
        num_trainable_layers=num_trainable_layers + 1,
        num_batches=5,
    )
    
    with open("gradient_fidelity_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nFidelity measurement completed")
    print(f"Results saved to gradient_fidelity_results.json")
