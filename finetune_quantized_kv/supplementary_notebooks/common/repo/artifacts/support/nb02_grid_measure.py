"""Measure NB02's paired W0 gradients for one model, quantizer, and bit width."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoTokenizer

import nb01_measure_forward as base

CELL, BITS, LAYERS = base.CELL, base.BITS, base.LAYERS
SEED = 20261025
STATS = ("dot", "candidate_sq", "reference_sq", "difference_sq", "n_elements")


def examples():
    name = "prompt_contract.json" if CELL == "llama_kivi" else f"prompt_contract_{CELL}.json"
    contract = json.loads((base.PACKAGE / name).read_bytes())
    entry, = contract["dataset_cache_files"]
    arrow = base.REPO.parent / "datasets" / entry["relative_path"]
    with arrow.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
    dataset = Dataset.from_file(str(arrow))
    tokenizer = AutoTokenizer.from_pretrained(str(base.BASE_SNAPSHOT), local_files_only=True)
    assert {x["dataset_index"] for x in contract["examples"]} == set(range(50, 62))
    for record in contract["examples"]:
        item = dataset[record["dataset_index"]]
        text = (f"Context:\n{item['context']}\n\nQuestion:\n{item['input']}\n\n"
                "Answer concisely from the context.")
        full = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                            tokenize=True, add_generation_prompt=True, return_tensors="pt")
        target = tokenizer(item["answers"][0] + (tokenizer.eos_token or ""), add_special_tokens=False,
                           return_tensors="pt").input_ids[:, :32].long()
        assert base.tensor_sha(full[:, -512:]) == record["prompt_sha256"]
        assert target.shape[1] > 0 and base.tensor_sha(target) == record["target_sha256"]
        for window in (512, 4096):
            prompt = full[:, -window:]
            yield record["sequence_id"], window, prompt, target


class IdentityBackward(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, z):
        with torch.no_grad():
            value = self.source(z)
        return value.detach() + (z - z.detach())


def load_modules(method):
    original = CELL == "llama_kivi" and BITS == 4
    modules = {}
    bindings = {}
    for layer in LAYERS:
        if original:
            path = (base.REPO / "reviewer_results/01_forward_fidelity/paper_kivi_4bit_W0"
                    / f"surrogates_layer_{layer}.pt")
        else:
            path = base.INPUTS / f"{method}_{layer}.pt"
        with path.open("rb") as stream:
            bindings[str(layer)] = hashlib.file_digest(stream, "sha256").hexdigest()
        cls = base.AttnOutputApproxLSQ if method == "lsq" else (
            base.LlamaMLP if base.FAMILY == "llama" else base.QwenMLP)
        module = cls().float()
        if method == "lsq":
            with torch.no_grad():
                module(torch.zeros(1, 4096))
        data = torch.load(path, map_location="cpu", weights_only=False)
        module.load_state_dict(data[method if original else "state_dict"], strict=True)
        modules[layer] = module.cuda().eval().requires_grad_(False)
    return modules, bindings


def backward(model, modules, params, ids, target):
    for layer, module in modules.items():
        model.model.layers[layer].self_attn.quant_approx = module
    model.zero_grad(set_to_none=True)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model.logits_to_keep = target.size(1)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
    logits = output.logits.float()
    assert logits.shape[:2] == target.shape
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite probe loss")
    loss.backward()
    if any(p.grad is None for p in params.values()):
        raise RuntimeError("An updated parameter has no gradient")
    return logits.detach(), {name: p.grad.detach() for name, p in params.items()}


from typing import Mapping
import numpy as np

@torch.no_grad()
def sufficient_stats(candidate: torch.Tensor, reference: torch.Tensor, chunk=2_000_000):
    a, b = candidate.reshape(-1), reference.reshape(-1)
    dot=candidate_sq=reference_sq=difference_sq=0.0
    for start in range(0,a.numel(),chunk):
        ac=a[start:start+chunk].float(); bc=b[start:start+chunk].float()
        dot += float((ac*bc).sum(dtype=torch.float64))
        candidate_sq += float(ac.square().sum(dtype=torch.float64))
        reference_sq += float(bc.square().sum(dtype=torch.float64))
        difference_sq += float((ac-bc).square().sum(dtype=torch.float64))
    return {"dot":dot,"candidate_sq":candidate_sq,"reference_sq":reference_sq,
            "difference_sq":difference_sq,"n_elements":a.numel()}

def metrics_from_stats(stats: Mapping[str,float]) -> dict[str,float]:
    eps=np.finfo(float).tiny; ref=max(stats["reference_sq"],eps); cand=max(stats["candidate_sq"],0.0)
    cosine=stats["dot"]/math.sqrt(max(cand*ref,eps))
    gamma=math.sqrt(cand/ref); rho=math.sqrt(max(stats["difference_sq"],0.0)/ref)
    formula=math.sqrt(max(1+gamma*gamma-2*gamma*cosine,0.0))
    return {"cosine":cosine,"gamma":gamma,"rho":rho,
            "rho_identity_error":abs(rho-formula)}


def compare(model, modules, wrappers, params, groups, prompt, target):
    ids = torch.cat([prompt, target[:, :-1]], dim=1).cuda()
    target = target.cuda()
    native_logits, native = backward(model, modules, params, ids, target)
    ref_logits, ref = backward(model, wrappers, params, ids, target)
    torch.testing.assert_close(native_logits, ref_logits, atol=0, rtol=0)
    per_tensor = {key: sufficient_stats(native[key], ref[key]) for key in params}
    rows = []
    for group, names in groups.items():
        total = {key: sum(per_tensor[name][key] for name in names) for key in STATS}
        if total["reference_sq"] <= 0 or not all(math.isfinite(v) for v in total.values()):
            raise ValueError(f"Invalid gradient statistics: {group}")
        rows.append(dict(group=group, **total, **metrics_from_stats(total)))
    assert next(x["difference_sq"] for x in rows if x["group"]=="lm_head") == 0
    assert all(x["rho_identity_error"] < 2e-6 for x in rows)
    model.zero_grad(set_to_none=True)
    return rows


def main():
    model = base.load_attention_model()
    model.config.use_cache = False
    model.requires_grad_(False)
    for i in LAYERS:
        model.model.layers[i].float()
    model.model.norm.float()
    model.lm_head.float()
    names = [f"model.layers.{i}.self_attn.o_proj.weight" for i in LAYERS]
    params = {key: model.get_parameter(key).requires_grad_(True)
              for key in names + ["model.norm.weight", "lm_head.weight"]}
    groups = {"path_sensitive_o_projections": names[:-1], "all_trainable": list(params),
              "lm_head": ["lm_head.weight"]}
    for i,name in zip(LAYERS,names):
        groups[f"o_projection_{i}"] = [name]
    probes = list(examples())
    for method in ("mlp", "lsq"):
        modules, bindings = load_modules(method)
        wrappers = {i: IdentityBackward(module) for i, module in modules.items()}
        for seq, window, prompt, target in probes:
            rows = compare(model, modules, wrappers, params, groups, prompt, target)
            data = dict(checkpoint="W0", cell=CELL, bits=BITS, method=method,
                        layers=LAYERS, group_parameters=groups, calibration_sha256=bindings,
                        sequence_id=seq, context_window=window, context_tokens=prompt.shape[1],
                        prompt_sha256=base.tensor_sha(prompt), target_sha256=base.tensor_sha(target),
                        identical_logits=True, rows=rows)
            path = base.OUT / f"{CELL}_{BITS}_{method}_{seq}_{window}.json"
            with path.with_suffix(".tmp").open("x") as stream:
                json.dump(data, stream, allow_nan=False)
            os.replace(path.with_suffix(".tmp"), path)
        for layer in LAYERS:
            model.model.layers[layer].self_attn.quant_approx = None
        del modules, wrappers
        print(f"Complete: {CELL} {BITS}-bit {method}, 24 paired probes", flush=True)


if __name__ == "__main__":
    main()
