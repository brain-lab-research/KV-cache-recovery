"""Fresh NB01 measurements for one model, quantizer, and bit width."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json
import math
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoTokenizer, LlamaConfig, Qwen3Config

REPO = Path(__file__).resolve().parents[2]
PACKAGES = REPO / "artifacts"
SEED = 20261105
SHADOW_NMSE_LIMIT = HOOK_NMSE_LIMIT = 2e-5
CELL, bit_string, model_dir, input_dir, output_dir = sys.argv[1:]
FAMILY, QUANT = CELL.split("_")
BITS = int(bit_string)
BASE_SNAPSHOT = Path(model_dir)
INPUTS = Path(input_dir)
OUT = Path(output_dir)
LAYERS = tuple(range(28, 32) if FAMILY == "llama" else range(32, 36))
if QUANT == "qjl":
    PACKAGE = PACKAGES / "43_qjl_forward_fidelity_w0_v3"
    sys.path.insert(0, str(PACKAGE))
    from qjl_import_policy import install_qjl_imports
    install_qjl_imports(REPO)
    from llama_qjl_collect_data import LlamaForCausalLM_QJL
    from qwen3_qjl_collect_data import Qwen3ForCausalLM_QJL
    from qwen_qjl_2bit_source_patch import load_patched_class
else:
    PACKAGE = PACKAGES / ("33_paired_forward_fidelity_w0_v6" if FAMILY == "llama" else "40_fullgrid_forward_fidelity_w0_v3")
    for location in (REPO, REPO.parents[3] / 'kivi_models', REPO.parents[2],
                     *sorted((REPO.parents[3] / 'kivi_models/quant/dist').glob("*.egg"))):
        sys.path.insert(0, str(location))
    from llama3_kivi_collect_data import LlamaForCausalLM_KIVI, apply_rotary_pos_emb, repeat_kv
    from qwen3_kivi_collect_data import Qwen3ForCausalLM_KIVI
from common_utils import untie_weights


def tensor_sha(tensor: Any) -> str:
    value = tensor.detach().cpu().contiguous()
    header = json.dumps(
        {"shape": list(value.shape), "dtype": str(value.dtype)}, sort_keys=True,
    ).encode()
    digest = hashlib.sha256(header)
    digest.update(value.view(__import__("torch").uint8).reshape(-1).numpy().tobytes())
    return digest.hexdigest()


class LSQPlusQuantizer(nn.Module):
    def __init__(self, n_bits=8, per_channel=False, ch_axis=-1, init_scale=0.02):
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

    @torch.no_grad()
    def _init_from_x(self, x):
        axis = self.ch_axis if self.ch_axis >= 0 else x.ndim + self.ch_axis
        channels = x.shape[axis]
        self.ch_dim_size.data = torch.tensor(channels, dtype=torch.long, device=x.device)
        flat = x.transpose(axis, -1).reshape(-1, channels)
        low, high = flat.min(0)[0], flat.max(0)[0]
        span = (high - low).clamp(min=1e-5)
        scale = span / (self.Qp - self.Qn)
        scale = torch.where(
            span > 1e-5, scale, torch.full_like(scale, self.init_scale_value),
        )
        zp = (-low / scale + self.Qn).clamp(self.Qn, self.Qp)
        self.scale_param = nn.Parameter(torch.log(torch.exp(scale) - 1.0).to(x))
        self.zp_param = nn.Parameter(zp.to(x))
        self.initialized.data = torch.tensor(True, dtype=torch.bool, device=x.device)

    def forward(self, x):
        if not self.initialized.item():
            self._init_from_x(x)
        scale, zp = F.softplus(self.scale_param), self.zp_param
        shape = [1] * x.ndim
        shape[self.ch_axis if self.ch_axis >= 0 else x.ndim + self.ch_axis] = -1
        scale, zp = scale.view(shape), zp.view(shape)
        scaled = x / scale + zp
        clamped = scaled.clamp(self.Qn, self.Qp)
        quantized = clamped + (torch.round(clamped) - clamped).detach()
        return (quantized - zp) * scale


class AttnOutputApproxLSQ(nn.Module):
    def __init__(self, dim=4096, hidden_dim=1024):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden_dim)
        self.act = nn.SiLU()
        self.lsq = LSQPlusQuantizer(8, True, -1)
        self.out_proj = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        self.lsq = self.lsq.float()
        hidden = self.act(self.in_proj(F.normalize(x, dim=-1)))
        return x + self.out_proj(self.lsq(hidden.float()).to(hidden.dtype))


class QwenMLP(nn.Module):
    def __init__(self, dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(),
            nn.Linear(2 * dim, 4 * dim), nn.GELU(),
            nn.Linear(4 * dim, 2 * dim), nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x):
        return x + self.net(F.normalize(x, dim=-1))


class LlamaMLP(nn.Module):
    def __init__(self, dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(F.normalize(x, dim=-1))


def qjl_config(bits: int):
    config_class = LlamaConfig if FAMILY == "llama" else Qwen3Config
    config = config_class.from_pretrained(str(BASE_SNAPSHOT), local_files_only=True)
    config.use_flash = False
    config.use_flash_attention = False
    config._flash_attn_2_enabled = False
    config._attn_implementation = "sdpa"
    config.attention_dropout = 0.0
    config.use_cache = True
    config.logits_to_keep = 1
    config.pretraining_tp = 1
    config.key_quantization_bits = 1024 if bits == 4 else 512
    config.key_quantization_bits_initial_layers = 2048 if bits == 4 else 1024
    config.initial_layers_count = 16
    config.outlier_count_general = 0
    config.outlier_count_initial_layers = 0
    config.value_quantization_bits = bits
    config.group_size = 32
    config.buffer_size = 64
    return config


@torch.inference_mode()
def collect_native(model, example):
    hook_values = {layer: [] for layer in LAYERS}
    handles = []
    for layer in LAYERS:
        attention = model.model.layers[layer].self_attn
        attention.log_data = True
        attention.original_attn_embs = []
        attention.quantized_attn_embs = []

        def hook(_module, hook_args, layer=layer):
            hook_values[layer].append(hook_args[0][0].detach().cpu().half())

        handles.append(attention.o_proj.register_forward_pre_hook(hook))
    prompt = example["prompt_ids"].cuda()
    continuation = example["continuation_ids"].cuda()
    output = past = None
    try:
        output = model(input_ids=prompt, use_cache=True, return_dict=True)
        past = output.past_key_values
        for offset in range(continuation.shape[1]):
            output = model(
                input_ids=continuation[:, offset:offset + 1],
                past_key_values=past, use_cache=True, return_dict=True,
            )
            past = output.past_key_values
        rows = {}
        checks = []
        quantization = []
        tokens = int(continuation.shape[1])
        for layer in LAYERS:
            attention = model.model.layers[layer].self_attn
            original = torch.cat(attention.original_attn_embs, dim=1)[0, -tokens:].float().cpu()
            quantized = torch.cat(attention.quantized_attn_embs, dim=1)[0, -tokens:].float().cpu()
            hooked = torch.cat(hook_values[layer], dim=0)[-tokens:].float()
            if (original.shape != quantized.shape or quantized.shape != hooked.shape
                    or original.ndim != 2 or original.shape[1] != 4096
                    or not torch.isfinite(original).all()
                    or not torch.isfinite(quantized).all()):
                raise RuntimeError(f"collector tensor contract: {layer}")
            hook_nmse = float(
                (hooked - quantized).square().sum()
                / quantized.square().sum().clamp_min(1e-12)
            )
            if not math.isfinite(hook_nmse) or hook_nmse > HOOK_NMSE_LIMIT:
                raise RuntimeError(f"deployed output hook mismatch: {layer}/{hook_nmse}")
            checks.append({"layer": layer, "check": "z_quant_o_proj_hook",
                           "nmse": hook_nmse})
            sse = float((original - quantized).square().sum(dtype=torch.float64))
            energy = float(quantized.square().sum(dtype=torch.float64))
            relative = sse / energy
            if not math.isfinite(relative) or sse <= 0 or energy <= 0 or relative <= 1e-12:
                raise RuntimeError(f"QJL quantization not observed: {layer}/{relative}")
            quantization.append({
                "layer": layer, "sse": sse, "target_energy": energy,
                "relative_error": relative, "observed": True,
            })
            rows[layer] = (original, quantized)
        return rows, checks, quantization
    finally:
        for handle in handles:
            handle.remove()
        for layer in LAYERS:
            attention = model.model.layers[layer].self_attn
            attention.log_data = False
            attention.original_attn_embs = []
            attention.quantized_attn_embs = []
        del prompt, continuation, output, past


@torch.inference_mode()
def predict(module, z_fp, z_quant):
    dtype = next(module.parameters()).dtype
    prediction = module(z_fp.to("cuda", dtype=dtype)).float().cpu().double()
    target = z_quant.double()
    error = prediction - target
    return {
        "sse": float(error.square().sum()),
        "target_energy": float(target.square().sum()),
        "dot": float((prediction * target).sum()),
        "pred_energy": float(prediction.square().sum()),
        "n_elements": int(error.numel()),
    }


def llama_kivi_config(bits: int):
    cfg=LlamaConfig.from_pretrained(str(BASE_SNAPSHOT),local_files_only=True)
    cfg.k_bits=bits; cfg.v_bits=bits; cfg.group_size=64; cfg.residual_length=64; cfg.kivi_chunk_size=2048
    cfg.use_cache=True; cfg.use_flash=False; cfg.use_flash_attention=False; cfg._flash_attn_2_enabled=False
    cfg._attn_implementation="sdpa"; cfg.attention_dropout=0.0
    return cfg


class ShadowCollector:
    def __init__(self,model,layers):
        self.model=model; self.layers=layers; self.shadow={i:{"k":None,"v":None} for i in layers}
        self.rows={}; self.context={}; self.handles=[]
    def __enter__(self):
        for i in self.layers:
            a=self.model.model.layers[i].self_attn
            self.handles.append(a.register_forward_pre_hook(self._attn(i),with_kwargs=True))
            self.handles.append(a.o_proj.register_forward_pre_hook(self._o(i)))
        return self
    def __exit__(self,*_):
        for h in self.handles: h.remove()
    def set_call(self,call,phase,positions): self.context={"call":call,"phase":phase,"positions":list(positions)}
    def _row(self,layer): return self.rows.setdefault((layer,self.context["call"]),{**self.context,"layer":layer})
    def _attn(self,layer):
        def hook(a,args,kwargs):
            hidden=args[0] if args else kwargs["hidden_states"]; pos=kwargs.get("position_ids"); mask=kwargs.get("attention_mask")
            b,q_len,_=hidden.shape
            if b!=1: raise RuntimeError("batch size must be 1")
            q=a.q_proj(hidden).view(b,q_len,a.num_heads,a.head_dim).transpose(1,2)
            k=a.k_proj(hidden).view(b,q_len,a.num_key_value_heads,a.head_dim).transpose(1,2)
            v=a.v_proj(hidden).view(b,q_len,a.num_key_value_heads,a.head_dim).transpose(1,2)
            cos,sin=a.rotary_emb(v,pos); q,k=apply_rotary_pos_emb(q,k,cos,sin,pos)
            oldk,oldv=self.shadow[layer]["k"],self.shadow[layer]["v"]; past=0 if oldk is None else oldk.shape[2]
            fullk=k if oldk is None else torch.cat([oldk,k],2); fullv=v if oldv is None else torch.cat([oldv,v],2)
            self.shadow[layer]={"k":fullk.detach(),"v":fullv.detach()}
            z=F.scaled_dot_product_attention(q,repeat_kv(fullk,a.num_key_value_groups),repeat_kv(fullv,a.num_key_value_groups),
                attn_mask=mask,dropout_p=0.0,is_causal=(mask is None and past==0 and q_len>1)).transpose(1,2).contiguous().reshape(b,q_len,a.hidden_size)
            self._row(layer)["z_fp"]=z[0].detach().cpu().half()
        return hook
    def _o(self,layer):
        def hook(_module,args): self._row(layer)["z_quant"]=args[0][0].detach().cpu().half()
        return hook


@torch.inference_mode()
def collect_llama_kivi(model,example):
    for layer in LAYERS:
        a=model.model.layers[layer].self_attn; a.original_attn_embs=[]; a.quantized_attn_embs=[]; a.log_data=True
    prompt=example["prompt_ids"].cuda(); continuation=example["continuation_ids"].cuda(); out=past=None
    try:
        with ShadowCollector(model,LAYERS) as c:
            p=prompt.shape[1]; c.set_call(0,"prefill",range(1,p+1)); out=model(input_ids=prompt,use_cache=True,return_dict=True); past=out.past_key_values
            for j in range(continuation.shape[1]):
                c.set_call(j+1,"decode",[p+j+1]); out=model(input_ids=continuation[:,j:j+1],past_key_values=past,use_cache=True,return_dict=True); past=out.past_key_values
        rows={}; checks=[]; quantization=[]
        for layer in LAYERS:
            decode=[c.rows[(layer,j)] for j in range(1,continuation.shape[1]+1)]
            zfp=torch.cat([r["z_fp"] for r in decode],0).float(); zq=torch.cat([r["z_quant"] for r in decode],0).float()
            built_fp=torch.cat(model.model.layers[layer].self_attn.original_attn_embs,dim=1)[0,-continuation.shape[1]:].float().cpu()
            built_q=torch.cat(model.model.layers[layer].self_attn.quantized_attn_embs,dim=1)[0,-continuation.shape[1]:].float().cpu()
            for name,builtin,shadow in (("z_fp",built_fp,zfp),("z_quant",built_q,zq)):
                nmse=float((builtin-shadow).square().sum()/shadow.square().sum().clamp_min(1e-12))
                if not math.isfinite(nmse) or nmse<0.0 or nmse>SHADOW_NMSE_LIMIT: raise RuntimeError(f"collector mismatch {layer}/{name}: {nmse}")
                checks.append({"layer":layer,"check":name,"nmse":nmse})
            quant_sse=float((zfp-zq).square().sum(dtype=torch.float64))
            quant_energy=float(zq.square().sum(dtype=torch.float64))
            quant_relative=quant_sse/quant_energy
            if (not math.isfinite(quant_relative) or quant_sse<=0 or quant_energy<=0
                    or quant_relative<=1e-12):
                raise RuntimeError(f"KIVI quantization not observed: {layer}/{quant_relative}")
            quantization.append({"layer":layer,"sse":quant_sse,"target_energy":quant_energy,
                                 "relative_error":quant_relative,"observed":True})
            rows[layer]=(zfp,zq)
        return rows,checks,quantization
    finally:
        for layer in LAYERS:
            a=model.model.layers[layer].self_attn; a.log_data=False; a.original_attn_embs=[]; a.quantized_attn_embs=[]
        del prompt,continuation,out,past


def qwen_kivi_config(bits: int):
    config = Qwen3Config.from_pretrained(str(BASE_SNAPSHOT), local_files_only=True)
    config.use_flash = False
    config.use_flash_attention = False
    config._flash_attn_2_enabled = False
    config._attn_implementation = "sdpa"
    config.attention_dropout = 0.0
    config.use_cache = True
    config.k_bits = config.v_bits = bits
    config.group_size = 64
    config.residual_length = 64
    config.kivi_chunk_size = 2048
    config.logits_to_keep = 1
    return config


def get_examples():
    contract_name = "prompt_contract.json" if CELL == "llama_kivi" else f"prompt_contract_{CELL}.json"
    contract = json.loads((PACKAGE / contract_name).read_bytes())
    entry, = contract["dataset_cache_files"]
    arrow = REPO.parent / "datasets" / entry["relative_path"]
    with arrow.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"]
    dataset = Dataset.from_file(str(arrow))
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_SNAPSHOT), local_files_only=True)
    examples = []
    for record in contract["examples"]:
        item = dataset[record["dataset_index"]]
        text = f"Context:\n{item['context']}\n\nQuestion:\n{item['input']}\n\nAnswer concisely from the context."
        prompt = tokenizer.apply_chat_template([{"role":"user", "content":text}], tokenize=True,
                                               add_generation_prompt=True, return_tensors="pt")[:, -512:]
        answer = item["answers"][0]
        target = tokenizer(answer + (tokenizer.eos_token or ""), add_special_tokens=False,
                           return_tensors="pt").input_ids[:, :32].long()
        assert tensor_sha(prompt) == record["prompt_sha256"] and tensor_sha(target) == record["target_sha256"]
        examples.append(dict(record, prompt_ids=prompt, continuation_ids=target))
    assert len(examples) == 12
    return examples

def load_attention_model():
    seed = 314159 if QUANT == "qjl" and BITS == 2 else SEED
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if QUANT == "kivi":
        cls = LlamaForCausalLM_KIVI if FAMILY == "llama" else Qwen3ForCausalLM_KIVI
        cfg = (llama_kivi_config if FAMILY == "llama" else qwen_kivi_config)(BITS)
    else:
        cfg = qjl_config(BITS)
        cls = LlamaForCausalLM_QJL if FAMILY == "llama" else Qwen3ForCausalLM_QJL
        if FAMILY == "qwen" and BITS == 2:
            cls, _ = load_patched_class(REPO.parents[3] / 'qjl_models/qwen3_qjl_collect_data.py')
    model = cls.from_pretrained(str(BASE_SNAPSHOT), config=cfg, low_cpu_mem_usage=True,
                                torch_dtype=torch.float16, local_files_only=True).cuda().eval()
    untie_weights(model)
    model.logits_to_keep = 1
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.log_data = False
        attn.quant_approx = None
        attn.use_flash = False
        attn._attn_implementation = "sdpa"
    if QUANT == "qjl" and BITS == 2:
        for i, layer in enumerate(model.model.layers):
            for slot in ("qjl", "qjl_initial_layers"):
                data = torch.load(INPUTS / "projections" / f"layer_{i}_{slot}.pt", map_location="cpu", weights_only=False)
                identity = data["identity"]
                assert (identity["cell"], identity["layer"], identity["slot"], identity["projection_seed"]) == (CELL, i, slot, 314159)
                sketch = getattr(layer.self_attn, slot)
                assert set(data["buffers"]) == {"proj_dir", "proj_dir_score", "proj_dir_quant"}
                for name, value in data["buffers"].items():
                    tensor = getattr(sketch, name)
                    assert tensor.shape == value.shape and tensor.dtype == value.dtype
                    tensor.copy_(value)
                    assert torch.equal(tensor.cpu(), value)
    return model

def load_frozen_modules():
    modules = {}
    for method in ("mlp", "lsq"):
        for layer in LAYERS:
            cls = AttnOutputApproxLSQ if method == "lsq" else (LlamaMLP if FAMILY == "llama" else QwenMLP)
            module = cls().cuda().float()
            if method == "lsq":
                module(torch.zeros(1,4096,device="cuda"))
            path = INPUTS / f"{method}_{layer}.pt"
            data = torch.load(path,map_location="cpu",weights_only=False)
            module.load_state_dict(data["state_dict"],strict=True)
            if BITS == 2:
                module.half()
                if method == "lsq":
                    module.lsq.float()
            modules[method,layer] = module.eval().requires_grad_(False)
    return modules

@torch.inference_mode()
def measure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    examples = get_examples()
    model = load_attention_model()
    modules = load_frozen_modules()
    for ex in examples:
        collect = collect_llama_kivi if CELL == "llama_kivi" else collect_native
        pairs, checks, baseline = collect(model, ex)
        rows = []
        for (method, layer), module in modules.items():
            stats = predict(module, *pairs[layer])
            assert all(math.isfinite(v) for v in stats.values()) and stats["target_energy"] > 0
            rows.append(dict(stats, method=method, layer=layer, bits=BITS, checkpoint="W0",
                             context_tokens=512, sequence_id=ex["sequence_id"]))
        part = dict(cell=CELL, bits=BITS, profile="paper", status="PASS",
                    sequence_id=ex["sequence_id"], answer_tokens=ex["answer_tokens"],
                    prompt_sha256=ex["prompt_sha256"], target_sha256=ex["target_sha256"],
                    native_quantization=baseline, collector_checks=checks, rows=rows)
        dest = OUT / "parts" / f"bits{BITS}_{ex['sequence_id']}.json"
        assert not dest.exists()
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(part, allow_nan=False))
        temp.replace(dest)
    print(f"Measured {CELL} {BITS}-bit: 12 fresh prompts",flush=True)

if __name__ == "__main__":
    measure()
