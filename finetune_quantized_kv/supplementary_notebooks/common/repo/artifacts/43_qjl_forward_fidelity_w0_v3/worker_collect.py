#!/usr/bin/env python3
"""Collect symmetric Llama3/Qwen3 QJL W0 forward-fidelity statistics."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable


SEED = 20261105
SCHEMA_VERSION = 1
BITS = (4, 2)
METHODS = ("mlp", "lsq")
PAPER_INDICES = tuple(range(50, 62))
CONTEXT_TOKENS = 512
BOOTSTRAP_DRAWS = 2000
HOOK_NMSE_LIMIT = 2e-5
BINDING_CONTRACT_SHA = "ee0e30e0a175f21e1ba60dc209c73a49c47fc3c96e3dd45d7271a348a205ce44"
CELL_SPECS = {
    "llama_qjl": {"family": "llama", "layers": (28, 29, 30, 31)},
    "qwen_qjl": {"family": "qwen", "layers": (32, 33, 34, 35)},
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, choices=tuple(CELL_SPECS))
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--profile", required=True, choices=("smoke", "paper"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--controller-path", required=True)
    parser.add_argument("--controller-sha", required=True)
    parser.add_argument("--worker-sha", required=True)
    return parser.parse_args()


A = args()
CELL = A.cell
FAMILY = CELL_SPECS[CELL]["family"]
LAYERS = CELL_SPECS[CELL]["layers"]
os.environ["CUDA_VISIBLE_DEVICES"] = str(A.gpu)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def find_repo() -> Path:
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".notebook_bundle_root").is_file():
            return candidate
    raise FileNotFoundError("run from KV-cache-recovery")


REPO = find_repo()
METHODS_ROOT = REPO.parent
MODEL_CACHE = METHODS_ROOT / "models"
DATASET_CACHE = METHODS_ROOT / "datasets"
RESULTS = Path(A.results_root).absolute()
PARTS = RESULTS / "parts"
SCRIPT = Path(__file__).resolve()
PACKAGE = SCRIPT.parent
for key, value in {
    "HF_HOME": METHODS_ROOT / ".hf_home",
    "TRANSFORMERS_CACHE": MODEL_CACHE,
    "HUGGINGFACE_HUB_CACHE": MODEL_CACHE,
    "HF_HUB_CACHE": MODEL_CACHE,
    "HF_DATASETS_CACHE": DATASET_CACHE,
    "HF_MODULES_CACHE": METHODS_ROOT / "modules",
    "XDG_CACHE_HOME": METHODS_ROOT / ".qjl_forward_xdg_cache",
    "CUDA_CACHE_PATH": METHODS_ROOT / ".qjl_forward_cuda_cache",
    "TORCH_EXTENSIONS_DIR": METHODS_ROOT / ".qjl_forward_torch_extensions",
    "TRITON_CACHE_DIR": METHODS_ROOT / ".qjl_forward_triton_cache",
}.items():
    os.environ[key] = str(value)
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[key] = "1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def tensor_sha(tensor: Any) -> str:
    value = tensor.detach().cpu().contiguous()
    header = json.dumps(
        {"shape": list(value.shape), "dtype": str(value.dtype)}, sort_keys=True,
    ).encode()
    digest = hashlib.sha256(header)
    digest.update(value.view(__import__("torch").uint8).reshape(-1).numpy().tobytes())
    return digest.hexdigest()


def mapping_sha(items: Iterable[tuple[str, Any]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps({
            "name": name, "shape": list(value.shape), "dtype": str(value.dtype),
        }, sort_keys=True).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def projection_buffer_sha(tensor: Any) -> str:
    value = tensor.detach().cpu()
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "shape": list(value.shape), "dtype": str(value.dtype),
        "stride": list(value.stride()),
    }, sort_keys=True).encode())
    digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def projection_mapping_sha(items: Iterable[tuple[str, Any]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu()
        digest.update(json.dumps({
            "name": name, "shape": list(value.shape),
            "dtype": str(value.dtype), "stride": list(value.stride()),
        }, sort_keys=True).encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def verify_parent() -> None:
    controller = Path(A.controller_path).resolve(strict=True)
    if controller.is_symlink() or sha(controller) != A.controller_sha:
        raise RuntimeError("controller SHA mismatch")
    if sha(SCRIPT) != A.worker_sha:
        raise RuntimeError("worker self SHA mismatch")
    command = Path(f"/proc/{os.getppid()}/cmdline")
    argv = [
        part.decode(errors="replace")
        for part in command.read_bytes().split(b"\0") if part
    ]
    if str(controller) not in argv:
        raise RuntimeError({"direct_worker_call_forbidden": argv})


verify_parent()
try:
    RESULTS.relative_to((REPO / "reviewer_results").absolute())
except ValueError as exc:
    raise RuntimeError("results root outside mapped reviewer_results") from exc
if RESULTS.is_symlink():
    raise RuntimeError("results root is symlink")
RESULTS.mkdir(parents=True, exist_ok=True)
PARTS.mkdir(parents=True, exist_ok=True)


def confined(base: Path, relative: str) -> Path:
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts or not value.parts:
        raise RuntimeError(f"unsafe bound path: {relative}")
    base = base.absolute()
    path = (base / value).absolute()
    try:
        path.relative_to(base)
    except ValueError as exc:
        raise RuntimeError(f"bound path escapes base: {relative}") from exc
    cursor = path.parent
    while cursor != base:
        if cursor.is_symlink():
            raise RuntimeError(f"symlink bound-path component: {cursor}")
        cursor = cursor.parent
    return path


def verify_record(row: dict[str, Any], base: Path = REPO,
                  allow_final_symlink: bool = False) -> dict[str, Any]:
    if set(row) != {"path", "bytes", "sha256", "is_symlink"}:
        raise RuntimeError(f"bound record schema drift: {row}")
    relative = Path(row["path"])
    if base == REPO and relative.parts and relative.parts[0] == "reviewer_comments":
        relative = Path("artifacts", *relative.parts[1:])
    if (base == REPO and relative.parts
            and relative.parts[0] in {"finetune_quantized_kv", "kivi_models", "qjl_models"}):
        base = REPO.parents[3]
    path = confined(base, str(relative))
    observed_link = path.is_symlink()
    if observed_link != bool(row["is_symlink"]):
        raise RuntimeError(f"record link-type drift: {path}")
    if observed_link and not allow_final_symlink:
        raise RuntimeError(f"bound record may not be a symlink: {path}")
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(base.resolve(strict=True))
    except ValueError as exc:
        raise RuntimeError(f"bound record resolves outside base: {path}") from exc
    if (not resolved.is_file() or resolved.stat().st_size != row["bytes"]
            or sha(resolved) != row["sha256"]):
        raise RuntimeError(f"record content drift: {path}")
    return {
        "path": row["path"], "bytes": resolved.stat().st_size,
        "sha256": sha(resolved), "is_symlink": observed_link,
    }


def verify_bindings() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    path = PACKAGE / "binding_contract.json"
    if not path.is_file() or path.is_symlink() or sha(path) != BINDING_CONTRACT_SHA:
        raise RuntimeError("binding contract SHA mismatch")
    contract = load_json(path)
    if (contract.get("status") != "SEALED"
            or contract.get("combined_sha256") != canonical({
                key: value for key, value in contract.items()
                if key != "combined_sha256"
            })):
        raise RuntimeError("binding contract internal digest mismatch")
    if contract.get("checkpoint") != "W0" or contract.get("bits") != [4, 2]:
        raise RuntimeError("binding checkpoint/bit contract drift")
    cell = contract.get("cells", {}).get(CELL)
    if (not isinstance(cell, dict) or cell.get("family") != FAMILY
            or cell.get("quantizer") != "qjl"
            or cell.get("layers") != list(LAYERS)):
        raise RuntimeError(f"QJL binding missing: {CELL}")
    expected_protocols = {
        "4": {
            "nominal_bits": 4, "key_sketch_dim_general": 1024,
            "key_sketch_dim_first_16": 2048, "value_bits": 4,
            "group_size": 32, "buffer_size": 64,
            "outliers_general": 0, "outliers_initial": 0,
        },
        "2": {
            "nominal_bits": 2, "key_sketch_dim_general": 512,
            "key_sketch_dim_first_16": 1024, "value_bits": 2,
            "group_size": 32, "buffer_size": 64,
            "outliers_general": 0, "outliers_initial": 0,
            "projection_seed": 314159,
        },
    }
    if cell.get("quantizer_protocols") != expected_protocols:
        raise RuntimeError("QJL quantizer protocol binding drift")
    projection4 = cell.get("four_bit_qjl_projection_binding")
    if projection4 != {
        "materialization": "model_constructor_global_torch_rng_v1",
        "torch_seed": SEED,
        "historical_worker_path": (
            "reviewer_comments/11_4bit_o_projection_probe_v1/"
            "run_4bit_o_probe.py"
        ),
        "historical_worker_sha256": (
            "65ef2803344f0ed7e1d2924cf43018bd1ff848a7bd17d89fa5c225b27e1bca30"
        ),
        "regular_sketch_dim": 1024,
        "initial_sketch_dim": 2048, "initial_layers_count": 16,
        "buffers": ["proj_dir", "proj_dir_score", "proj_dir_quant"],
        "runtime_fingerprint_required": True,
    }:
        raise RuntimeError("4-bit QJL projection binding drift")
    split = cell.get("calibration_evaluation_split")
    if split != {
        "calibration_dataset": "GSM8K train",
        "calibration_indices": list(range(1000, 1050)),
        "evaluation_dataset": "LongBench HotpotQA test",
        "evaluation_indices": list(PAPER_INDICES),
        "disjoint": True,
        "four_bit_calibration_provenance_sha256": sha(
            REPO / cell["root4"] / "calibration/provenance.json"
        ),
        "two_bit_calibration_provenance_sha256": sha(
            REPO / cell["root2"] / "calibration/provenance.json"
        ),
    }:
        raise RuntimeError("calibration/evaluation split binding drift")
    evidence = [verify_record(row) for row in cell["evidence"]]
    sources = [verify_record(row) for row in cell["sources"]]
    surrogates = []
    for bits in BITS:
        for method in METHODS:
            for layer in LAYERS:
                actual = verify_record(
                    cell["surrogates"][str(bits)][method][str(layer)]
                )
                surrogates.append({
                    "bits": bits, "method": method, "layer": layer, **actual,
                })
    projection_manifest = verify_record(cell["projection_manifest"])
    projection_artifacts = [
        verify_record(row) for row in cell["projection_artifacts"]
    ]
    for relative in ("validation.json", "calibration/validation.json"):
        for root_key in ("depth4", "root2"):
            candidate = REPO / cell[root_key] / relative
            if candidate.is_file() and load_json(candidate).get("status") != "PASS":
                raise RuntimeError(f"non-PASS source binding: {candidate}")
    snapshot_root = MODEL_CACHE / cell["snapshot_root"]
    if (snapshot_root.is_symlink() or not snapshot_root.is_dir()
            or MODEL_CACHE.resolve(strict=True) not in
            snapshot_root.resolve(strict=True).parents):
        raise RuntimeError("snapshot root identity/confinement drift")
    snapshot = cell["snapshot_fingerprint"]
    records = snapshot.get("files", [])
    if not records:
        raise RuntimeError("empty snapshot inventory")
    expected_snapshot_inventory = {
        (row["path"], "symlink" if row["is_symlink"] else "file")
        for row in records
    }
    actual_snapshot_inventory = set()
    for entry in snapshot_root.rglob("*"):
        kind = (
            "symlink" if entry.is_symlink()
            else "file" if entry.is_file()
            else "directory" if entry.is_dir()
            else "other"
        )
        actual_snapshot_inventory.add((
            str(entry.relative_to(snapshot_root)), kind,
        ))
    if actual_snapshot_inventory != expected_snapshot_inventory:
        raise RuntimeError({
            "snapshot_inventory": sorted(actual_snapshot_inventory),
            "expected": sorted(expected_snapshot_inventory),
        })
    snapshot_actual = []
    for row in records:
        if set(row) != {
                "path", "resolved_path", "bytes", "sha256", "is_symlink"}:
            raise RuntimeError(f"snapshot record schema drift: {row}")
        source = confined(snapshot_root, row["path"])
        if bool(source.is_symlink()) != bool(row["is_symlink"]):
            raise RuntimeError(f"snapshot link drift: {source}")
        resolved = source.resolve(strict=True)
        expected_path = confined(MODEL_CACHE, row["resolved_path"])
        expected = expected_path.resolve(strict=True)
        try:
            resolved.relative_to(MODEL_CACHE.resolve(strict=True))
        except ValueError as exc:
            raise RuntimeError(f"snapshot target escapes model cache: {source}") from exc
        if (resolved != expected or resolved.stat().st_size != row["bytes"]
                or sha(resolved) != row["sha256"]):
            raise RuntimeError(f"snapshot drift: {source}")
        snapshot_actual.append({
            "path": row["path"], "resolved_path": row["resolved_path"],
            "bytes": resolved.stat().st_size, "sha256": sha(resolved),
            "is_symlink": source.is_symlink(),
            "link_target": os.readlink(source) if source.is_symlink() else None,
        })
    prompt_row = cell["prompt_contract"]
    prompt_path = PACKAGE / prompt_row["path"]
    if (prompt_path.stat().st_size != prompt_row["bytes"]
            or sha(prompt_path) != prompt_row["sha256"]):
        raise RuntimeError("prompt-contract byte drift")
    prompt = load_json(prompt_path)
    if prompt.get("combined_sha256") != canonical({
        key: value for key, value in prompt.items() if key != "combined_sha256"
    }):
        raise RuntimeError("prompt-contract digest drift")
    recheck = {
        "version": 1, "cell": CELL,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
        "binding_contract_combined_sha256": contract["combined_sha256"],
        "evidence": evidence, "sources": sources, "surrogates": surrogates,
        "projection_manifest": projection_manifest,
        "projection_artifacts": projection_artifacts,
        "snapshot": {
            "root": cell["snapshot_root"],
            "manifest_sha256": snapshot["sha256"],
            "inventory": sorted(
                [{"path": path, "type": kind}
                 for path, kind in actual_snapshot_inventory],
                key=lambda row: (row["path"], row["type"]),
            ),
            "records": snapshot_actual,
            "records_sha256": canonical(snapshot_actual),
        },
        "prompt_contract": {
            "path": prompt_row["path"], "bytes": prompt_path.stat().st_size,
            "sha256": sha(prompt_path),
            "combined_sha256": prompt["combined_sha256"],
        },
        "calibration_evaluation_split": split,
    }
    recheck["combined_sha256"] = canonical(recheck)
    return contract, prompt, recheck


BINDING, PROMPT_CONTRACT, BINDING_RECHECK = verify_bindings()
SPEC = BINDING["cells"][CELL]
BASE_SNAPSHOT = MODEL_CACHE / SPEC["snapshot_root"]


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, LlamaConfig, Qwen3Config

if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))
from qjl_import_policy import install_qjl_imports

QJL_IMPORT_ATTESTATION = install_qjl_imports(REPO)
from common_utils import untie_weights
from llama_qjl_collect_data import LlamaForCausalLM_QJL
from qwen3_qjl_collect_data import Qwen3ForCausalLM_QJL
from qwen_qjl_2bit_source_patch import load_patched_class
if not QJL_IMPORT_ATTESTATION.get("records"):
    raise RuntimeError("empty QJL Python-package attestation")


def verify_native_extension() -> dict[str, Any]:
    fingerprint = SPEC.get("two_bit_native_extension_fingerprint")
    if not fingerprint:
        raise RuntimeError("missing native extension fingerprint")
    loaded = []
    for row in fingerprint.get("records", []):
        module = importlib.import_module(row["module"])
        path = Path(module.__file__).resolve(strict=True)
        if (path.name != row["filename"] or path.stat().st_size != row["bytes"]
                or sha(path) != row["sha256"]):
            raise RuntimeError(f"native extension drift: {path}")
        loaded.append({
            "module": row["module"], "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha(path),
        })
    if not loaded:
        raise RuntimeError("empty native extension inventory")
    return {"manifest_sha256": fingerprint["sha256"], "records": loaded}


NATIVE_EXTENSION = verify_native_extension()


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_all()
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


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


def build_surrogate(method: str) -> nn.Module:
    if method == "lsq":
        return AttnOutputApproxLSQ()
    return LlamaMLP() if FAMILY == "llama" else QwenMLP()


def surrogate_path(bits: int, method: str, layer: int) -> Path:
    row = SPEC["surrogates"][str(bits)][method][str(layer)]
    return REPO / row["path"]


def load_surrogates(bits: int, method: str) -> dict[int, nn.Module]:
    output = {}
    for layer in LAYERS:
        path = surrogate_path(bits, method, layer)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload.get("state_dict")
        if (not isinstance(state, dict) or not state
                or any(not torch.is_tensor(v) or not torch.isfinite(v).all()
                       for v in state.values())):
            raise RuntimeError(f"invalid surrogate state: {path}")
        if payload.get("state_sha256") not in (None, mapping_sha(state.items())):
            raise RuntimeError(f"surrogate state digest mismatch: {path}")
        identity = payload.get("identity", {})
        if identity.get("method") not in (None, method):
            raise RuntimeError(f"surrogate method mismatch: {path}")
        if int(identity.get("layer", layer)) != layer:
            raise RuntimeError(f"surrogate layer mismatch: {path}")
        module = build_surrogate(method).cuda().float()
        if method == "lsq":
            with torch.no_grad():
                module(torch.zeros(1, 4096, device="cuda"))
        module.load_state_dict(state, strict=True)
        for name, source in state.items():
            installed = module.state_dict()[name].detach().cpu()
            if not torch.equal(installed, source):
                raise RuntimeError(f"installed surrogate mismatch: {path}:{name}")
        if bits == 2:
            module = module.half()
            if method == "lsq":
                module.lsq = module.lsq.float()
        output[layer] = module.eval().requires_grad_(False)
    return output


TOKENIZER = AutoTokenizer.from_pretrained(
    str(BASE_SNAPSHOT), local_files_only=True, trust_remote_code=True,
)
if TOKENIZER.pad_token_id is None:
    TOKENIZER.pad_token_id = TOKENIZER.eos_token_id


def examples() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = load_dataset(
        "THUDM/LongBench", "hotpotqa", split="test",
        cache_dir=str(DATASET_CACHE), trust_remote_code=True,
        download_mode="reuse_dataset_if_exists",
    )
    for row in PROMPT_CONTRACT["dataset_cache_files"]:
        path = DATASET_CACHE / row["relative_path"]
        if (path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]):
            raise RuntimeError("dataset cache drift")
    if str(getattr(raw, "_fingerprint", "")) != PROMPT_CONTRACT["dataset_fingerprint"]:
        raise RuntimeError("dataset fingerprint drift")
    wanted = (50,) if A.profile == "smoke" else PAPER_INDICES
    expected = {
        int(row["dataset_index"]): row for row in PROMPT_CONTRACT["examples"]
    }
    output = []
    records = []
    for index in wanted:
        item = raw[index]
        text = (
            f"Context:\n{item['context']}\n\nQuestion:\n{item['input']}\n\n"
            "Answer concisely from the context."
        )
        prompt = TOKENIZER.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True,
            add_generation_prompt=True, return_tensors="pt",
        ).cpu()[:, -CONTEXT_TOKENS:]
        answers = item.get("answers", [])
        answer = str(answers[0] if isinstance(answers, list) and answers else answers)
        target = TOKENIZER(
            answer + (TOKENIZER.eos_token or ""), add_special_tokens=False,
            return_tensors="pt",
        ).input_ids[:, :32].long()
        gradient_input = torch.cat([prompt, target[:, :-1]], dim=1)
        row = {
            "sequence_id": f"hotpotqa-{index}", "dataset_index": index,
            "context_tokens": 512, "answer_tokens": int(target.shape[1]),
            "prompt_sha256": tensor_sha(prompt), "target_sha256": tensor_sha(target),
            "gradient_input_sha256": tensor_sha(gradient_input),
        }
        if row != expected[index]:
            raise RuntimeError({"prompt_tensor_drift": index})
        records.append(row)
        output.append({**row, "prompt_ids": prompt, "continuation_ids": target})
    manifest = {
        "version": 1, "cell": CELL, "profile": A.profile,
        "indices": list(wanted), "context_tokens": 512, "examples": records,
        "prompt_contract_sha256": SPEC["prompt_contract"]["sha256"],
        "prompt_contract_combined_sha256": PROMPT_CONTRACT["combined_sha256"],
        "combined_sha256": "",
    }
    manifest["combined_sha256"] = canonical({
        key: value for key, value in manifest.items() if key != "combined_sha256"
    })
    return output, manifest


def model_config(bits: int):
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


PROJECTION_BUFFERS = ("proj_dir", "proj_dir_score", "proj_dir_quant")


def restore_two_bit_projections(model: nn.Module) -> dict[str, Any]:
    manifest_path = REPO / SPEC["projection_manifest"]["path"]
    manifest = load_json(manifest_path)
    depth = 32 if FAMILY == "llama" else 36
    if (manifest.get("status") != "PASS"
            or manifest.get("version") != 1
            or manifest.get("projection_seed") != 314159
            or manifest.get("expected_tensors") != 2 * depth
            or len(manifest.get("tensors", [])) != 2 * depth
            or manifest.get("spec", {}).get("cell") != CELL
            or manifest.get("spec", {}).get("regular_dim") != 512
            or manifest.get("spec", {}).get("initial_dim") != 1024):
        raise RuntimeError("2-bit QJL projection manifest semantic drift")
    seen = set()
    runtime = []
    root = REPO / SPEC["root2"] / "calibration"
    for entry in manifest["tensors"]:
        layer = int(entry["layer"])
        slot = str(entry["slot"])
        key = (layer, slot)
        if key in seen or slot not in ("qjl", "qjl_initial_layers"):
            raise RuntimeError(f"duplicate/invalid QJL projection entry: {key}")
        seen.add(key)
        relative = Path(str(entry["file"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe QJL projection path: {relative}")
        path = root / relative
        if path.is_symlink() or not path.is_file() or sha(path) != entry["file_sha256"]:
            raise RuntimeError(f"QJL projection file drift: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        identity = payload.get("identity", {})
        if (identity.get("cell") != CELL or identity.get("layer") != layer
                or identity.get("slot") != slot
                or identity.get("projection_seed") != 314159):
            raise RuntimeError(f"QJL projection identity drift: {path}")
        buffers = payload.get("buffers", {})
        if (set(buffers) != set(PROJECTION_BUFFERS)
                or projection_mapping_sha(buffers.items())
                != payload.get("tensor_sha256")
                or payload.get("tensor_sha256") != entry.get("tensor_sha256")):
            raise RuntimeError(f"QJL projection tensor digest drift: {path}")
        sketch = getattr(model.model.layers[layer].self_attn, slot)
        observed = {}
        for name in PROJECTION_BUFFERS:
            source = buffers[name]
            metadata = entry["buffers"][name]
            if (not source.is_contiguous() or source.dtype != torch.float32
                    or list(source.shape) != metadata["shape"]
                    or list(source.stride()) != metadata["stride"]
                    or str(source.dtype) != metadata["dtype"]
                    or projection_buffer_sha(source) != metadata["sha256"]):
                raise RuntimeError(f"QJL projection buffer drift: {path}:{name}")
            target = getattr(sketch, name)
            if target.shape != source.shape or target.dtype != source.dtype:
                raise RuntimeError(f"QJL runtime projection shape drift: {path}:{name}")
            with torch.no_grad():
                target.copy_(source.to(target.device))
            if not torch.equal(target.detach().cpu(), source):
                raise RuntimeError(f"QJL runtime projection restore drift: {path}:{name}")
            observed[name] = {
                "shape": list(target.shape), "dtype": str(target.dtype),
                "stride": list(target.stride()),
                "sha256": projection_buffer_sha(target),
            }
        runtime.append({
            "layer": layer, "slot": slot, "file": entry["file"],
            "file_sha256": entry["file_sha256"],
            "tensor_sha256": projection_mapping_sha(
                (name, getattr(sketch, name)) for name in PROJECTION_BUFFERS
            ),
            "buffers": observed,
        })
    expected = {
        (layer, slot) for layer in range(depth)
        for slot in ("qjl", "qjl_initial_layers")
    }
    if seen != expected:
        raise RuntimeError("QJL projection restore inventory mismatch")
    runtime.sort(key=lambda row: (row["layer"], row["slot"]))
    return {
        "bits": 2, "source": "sealed_projection_artifacts",
        "projection_seed": 314159,
        "manifest_path": SPEC["projection_manifest"]["path"],
        "manifest_sha256": sha(manifest_path), "records": runtime,
        "records_sha256": canonical(runtime),
    }


def runtime_projection_fingerprint(model: nn.Module, bits: int) -> dict[str, Any]:
    records = []
    for layer, decoder in enumerate(model.model.layers):
        for slot in ("qjl", "qjl_initial_layers"):
            sketch = getattr(decoder.self_attn, slot)
            buffers = {
                name: {
                    "shape": list(getattr(sketch, name).shape),
                    "dtype": str(getattr(sketch, name).dtype),
                    "stride": list(getattr(sketch, name).stride()),
                    "sha256": projection_buffer_sha(getattr(sketch, name)),
                }
                for name in PROJECTION_BUFFERS
            }
            records.append({
                "layer": layer, "slot": slot, "buffers": buffers,
                "tensor_sha256": projection_mapping_sha(
                    (name, getattr(sketch, name)) for name in PROJECTION_BUFFERS
                ),
            })
    records.sort(key=lambda row: (row["layer"], row["slot"]))
    return {
        "bits": bits,
        "source": "deterministic_model_constructor" if bits == 4
        else "sealed_projection_artifacts",
        "projection_seed": SEED if bits == 4 else 314159,
        "records": records, "records_sha256": canonical(records),
    }


def load_model(bits: int) -> tuple[nn.Module, dict[str, Any]]:
    seed_all(SEED if bits == 4 else 314159)
    patch_attestation = None
    if FAMILY == "llama":
        model_class = LlamaForCausalLM_QJL
    elif bits == 2:
        model_class, patch_attestation = load_patched_class(
            REPO.parents[3] / 'qjl_models/qwen3_qjl_collect_data.py'
        )
    else:
        model_class = Qwen3ForCausalLM_QJL
    model = model_class.from_pretrained(
        str(BASE_SNAPSHOT), config=model_config(bits), low_cpu_mem_usage=True,
        torch_dtype=torch.float16, local_files_only=True,
    ).cuda().eval()
    expected_depth = 32 if FAMILY == "llama" else 36
    if len(model.model.layers) != expected_depth:
        raise RuntimeError(f"unexpected {FAMILY} depth")
    untie_weights(model)
    model.logits_to_keep = 1
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.log_data = False
        attention.quant_approx = None
        attention.use_flash = False
        attention._attn_implementation = "sdpa"
    restored = restore_two_bit_projections(model) if bits == 2 else None
    runtime = runtime_projection_fingerprint(model, bits)
    if restored is not None and restored["records_sha256"] != runtime["records_sha256"]:
        # The restore records include file identity, while runtime records do not;
        # compare the per-buffer hashes below instead of their container digest.
        restored_map = {
            (row["layer"], row["slot"]): row["buffers"]
            for row in restored["records"]
        }
        runtime_map = {
            (row["layer"], row["slot"]): row["buffers"]
            for row in runtime["records"]
        }
        if restored_map != runtime_map:
            raise RuntimeError("2-bit QJL runtime projection fingerprint mismatch")
    return model, {
        "bits": bits, "family": FAMILY,
        "quantizer_protocol": SPEC["quantizer_protocols"][str(bits)],
        "qwen_source_patch": patch_attestation,
        "projection_restore": restored,
        "projection_runtime": runtime,
    }


@torch.inference_mode()
def collect_pair(model, example):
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


def main() -> None:
    with (RESULTS / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exs, prompt_manifest = examples()
        atomic_json(prompt_manifest, RESULTS / "prompt_manifest.json")
        source_manifest = {
            "version": 1, "status": "PASS", "cell": CELL,
            "binding_contract_sha256": BINDING_CONTRACT_SHA,
            "binding_contract_combined_sha256": BINDING["combined_sha256"],
            "binding_recheck": BINDING_RECHECK,
            "native_extension": NATIVE_EXTENSION,
            "qjl_import": QJL_IMPORT_ATTESTATION,
        }
        source_manifest["combined_sha256"] = canonical(source_manifest)
        atomic_json(source_manifest, RESULTS / "source_manifest.json")
        events = []
        for bits in BITS:
            started = time.time()
            model, model_attestation = load_model(bits)
            events.append({
                "bits": bits, "event": "model_loaded",
                "seconds": time.time() - started,
                "attestation": model_attestation,
            })
            modules = {method: load_surrogates(bits, method) for method in METHODS}
            for example in exs:
                path = PARTS / f"bits{bits}_{example['sequence_id']}.json"
                if path.exists():
                    raise RuntimeError(f"refuse to overwrite part: {path}")
                pairs, checks, quantization = collect_pair(model, example)
                rows = []
                for method in METHODS:
                    for layer in LAYERS:
                        row = {
                            "schema_version": SCHEMA_VERSION, "cell": CELL,
                            "bits": bits, "checkpoint": "W0", "method": method,
                            "layer": layer, "sequence_id": example["sequence_id"],
                            "dataset_index": example["dataset_index"],
                            "context_tokens": CONTEXT_TOKENS,
                            "prompt_sha256": example["prompt_sha256"],
                            "target_sha256": example["target_sha256"],
                        }
                        row.update(predict(modules[method][layer], *pairs[layer]))
                        rows.append(row)
                payload = {
                    "schema_version": SCHEMA_VERSION, "status": "PASS",
                    "profile": A.profile, "cell": CELL, "bits": bits,
                    "sequence_id": example["sequence_id"],
                    "dataset_index": example["dataset_index"],
                    "prompt_sha256": example["prompt_sha256"],
                    "target_sha256": example["target_sha256"],
                    "answer_tokens": example["answer_tokens"],
                    "gradient_input_sha256": example["gradient_input_sha256"],
                    "rows": rows, "collector_checks": checks,
                    "native_quantization": quantization,
                }
                payload["combined_sha256"] = canonical(payload)
                atomic_json(payload, path)
                del pairs, rows
                gc.collect()
            del model, modules
            torch.cuda.empty_cache()
            gc.collect()
        provenance = {
            "schema_version": SCHEMA_VERSION, "status": "COLLECTED",
            "profile": A.profile, "cell": CELL, "checkpoint": "W0",
            "bits": list(BITS), "methods": list(METHODS), "layers": list(LAYERS),
            "indices": [row["dataset_index"] for row in exs],
            "context_tokens": CONTEXT_TOKENS,
            "primary_estimand": (
                "frozen_surrogate(z_fp) vs deployed/native cached-QJL "
                "attention output z_quant"
            ),
            "nmse_definition": (
                "sum squared error / sum squared deployed/native output norm"
            ),
            "cosine_definition": "pooled dot / sqrt(pooled energies)",
            "recovery_fine_tuning": False, "trained_state_read": False,
            "events": events, "worker_sha256": A.worker_sha,
            "controller_sha256": A.controller_sha,
            "binding_contract_sha256": BINDING_CONTRACT_SHA,
            "source_manifest_sha256": sha(RESULTS / "source_manifest.json"),
            "prompt_manifest_sha256": sha(RESULTS / "prompt_manifest.json"),
        }
        provenance["combined_sha256"] = canonical(provenance)
        atomic_json(provenance, RESULTS / "provenance.json")
        print(json.dumps({
            "status": "COLLECTED", "cell": CELL,
            "parts": len(BITS) * len(exs),
        }, sort_keys=True))


if __name__ == "__main__":
    main()
