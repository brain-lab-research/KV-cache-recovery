#!/usr/bin/env python3
"""Strict independent validator for Llama3/Qwen3 QJL forward fidelity."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


SEED = 20261105
SCHEMA_VERSION = 1
BITS = (4, 2)
METHODS = ("mlp", "lsq")
PAPER_INDICES = tuple(range(50, 62))
BOOTSTRAP_DRAWS = 2000
HOOK_NMSE_LIMIT = 2e-5
BINDING_CONTRACT_SHA = "ee0e30e0a175f21e1ba60dc209c73a49c47fc3c96e3dd45d7271a348a205ce44"
CELL_SPECS = {
    "llama_qjl": {"family": "llama", "layers": (28, 29, 30, 31)},
    "qwen_qjl": {"family": "qwen", "layers": (32, 33, 34, 35)},
}
GPU012_IDLE_MEMORY_MAX_MIB = 64
GPU012_IDLE_UTILIZATION_MAX_PERCENT = 0
PROMPT_EXAMPLE_FIELDS = {
    "sequence_id", "dataset_index", "context_tokens", "answer_tokens",
    "prompt_sha256", "target_sha256", "gradient_input_sha256",
}
PROMPT_CONTRACT_FIELDS = {
    "version", "cell", "model_family", "dataset", "split", "indices",
    "context_tokens", "continuation_policy", "configuration",
    "tokenizer_snapshot", "dataset_fingerprint", "dataset_cache_files",
    "examples", "combined_sha256",
}
PROMPT_MANIFEST_FIELDS = {
    "version", "cell", "profile", "indices", "context_tokens", "examples",
    "prompt_contract_sha256", "prompt_contract_combined_sha256",
    "combined_sha256",
}
PART_FIELDS = {
    "schema_version", "status", "profile", "cell", "bits", "sequence_id",
    "dataset_index", "prompt_sha256", "target_sha256", "answer_tokens",
    "gradient_input_sha256", "rows", "collector_checks",
    "native_quantization", "combined_sha256",
}
METRIC_ROW_FIELDS = {
    "schema_version", "cell", "bits", "checkpoint", "method", "layer",
    "sequence_id", "dataset_index", "context_tokens", "prompt_sha256",
    "target_sha256", "sse", "target_energy", "dot", "pred_energy",
    "n_elements",
}
COLLECTOR_CHECK_FIELDS = {"layer", "check", "nmse"}
NATIVE_QUANTIZATION_FIELDS = {
    "layer", "sse", "target_energy", "relative_error", "observed",
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, choices=tuple(CELL_SPECS))
    parser.add_argument("--profile", required=True, choices=("smoke", "paper"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--controller-path", required=True)
    parser.add_argument("--controller-sha", required=True)
    parser.add_argument("--worker-sha", required=True)
    parser.add_argument("--validator-sha", required=True)
    return parser.parse_args()


A = args()
CELL = A.cell
FAMILY = CELL_SPECS[CELL]["family"]
LAYERS = CELL_SPECS[CELL]["layers"]
ROOT = Path(A.results_root).absolute()
SCRIPT = Path(__file__).resolve()
PACKAGE = SCRIPT.parent


def find_repo() -> Path:
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".notebook_bundle_root").is_file():
            return candidate
    raise FileNotFoundError("run from KV-cache-recovery")


REPO = find_repo()
METHODS_ROOT = REPO.parent
MODEL_CACHE = METHODS_ROOT / "models"
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))
from qjl_import_policy import install_qjl_imports

for key, value in {
    "XDG_CACHE_HOME": METHODS_ROOT / ".qjl_forward_xdg_cache",
    "CUDA_CACHE_PATH": METHODS_ROOT / ".qjl_forward_cuda_cache",
    "TORCH_EXTENSIONS_DIR": METHODS_ROOT / ".qjl_forward_torch_extensions",
    "TRITON_CACHE_DIR": METHODS_ROOT / ".qjl_forward_triton_cache",
}.items():
    os.environ[key] = str(value)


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


def load(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def bound_prompt_examples(
        prompt_contract: dict[str, Any], indices: tuple[int, ...]
) -> list[dict[str, Any]]:
    if (set(prompt_contract) != PROMPT_CONTRACT_FIELDS
            or prompt_contract.get("version") != 1
            or prompt_contract.get("cell") != CELL
            or prompt_contract.get("indices") != list(PAPER_INDICES)
            or prompt_contract.get("context_tokens") != 512
            or prompt_contract.get("combined_sha256") != canonical({
                key: value for key, value in prompt_contract.items()
                if key != "combined_sha256"
            })):
        raise RuntimeError("prompt-contract exact schema/identity drift")
    records = prompt_contract.get("examples")
    if not isinstance(records, list) or len(records) != len(PAPER_INDICES):
        raise RuntimeError("prompt-contract example cardinality drift")
    for offset, index in enumerate(PAPER_INDICES):
        row = records[offset]
        if (not isinstance(row, dict) or set(row) != PROMPT_EXAMPLE_FIELDS
                or row.get("sequence_id") != f"hotpotqa-{index}"
                or row.get("dataset_index") != index
                or row.get("context_tokens") != 512
                or not isinstance(row.get("answer_tokens"), int)
                or row["answer_tokens"] <= 0
                or not all(is_sha256(row.get(name)) for name in (
                    "prompt_sha256", "target_sha256", "gradient_input_sha256",
                ))):
            raise RuntimeError(f"prompt-contract example drift: {index}")
    selected = [records[PAPER_INDICES.index(index)] for index in indices]
    if (len({row["sequence_id"] for row in selected}) != len(indices)
            or len({row["dataset_index"] for row in selected}) != len(indices)
            or len({row["prompt_sha256"] for row in selected}) != len(indices)
            or len({row["gradient_input_sha256"] for row in selected})
            != len(indices)):
        raise RuntimeError("prompt-contract overlap detected")
    return selected


def verify_prompt_manifest(
        manifest: dict[str, Any], prompt_contract: dict[str, Any],
        indices: tuple[int, ...], profile: str, prompt_contract_sha: str,
) -> list[dict[str, Any]]:
    selected = bound_prompt_examples(prompt_contract, indices)
    expected_body = {
        "version": 1, "cell": CELL, "profile": profile,
        "indices": list(indices), "context_tokens": 512,
        "examples": selected,
        "prompt_contract_sha256": prompt_contract_sha,
        "prompt_contract_combined_sha256": prompt_contract["combined_sha256"],
    }
    if (not isinstance(manifest, dict)
            or set(manifest) != PROMPT_MANIFEST_FIELDS
            or {key: value for key, value in manifest.items()
                if key != "combined_sha256"} != expected_body
            or manifest.get("combined_sha256") != canonical(expected_body)):
        raise RuntimeError("prompt manifest exact binding mismatch")
    return selected


def atomic(value: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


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


def verify_bound_record(row: dict[str, Any], base: Path = REPO,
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
        raise RuntimeError(f"bound record content drift: {path}")
    return {
        "path": row["path"], "bytes": resolved.stat().st_size,
        "sha256": sha(resolved), "is_symlink": observed_link,
    }


def independent_binding_recheck(
        binding: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cell = binding.get("cells", {}).get(CELL)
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
    if cell.get("four_bit_qjl_projection_binding") != {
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
    evidence = [verify_bound_record(row) for row in cell["evidence"]]
    sources = [verify_bound_record(row) for row in cell["sources"]]
    surrogates = []
    for bits in BITS:
        for method in METHODS:
            for layer in LAYERS:
                actual = verify_bound_record(
                    cell["surrogates"][str(bits)][method][str(layer)]
                )
                surrogates.append({
                    "bits": bits, "method": method, "layer": layer, **actual,
                })
    projection_manifest = verify_bound_record(cell["projection_manifest"])
    projection_artifacts = [
        verify_bound_record(row) for row in cell["projection_artifacts"]
    ]
    snapshot_root = MODEL_CACHE / cell["snapshot_root"]
    if (snapshot_root.is_symlink() or not snapshot_root.is_dir()
            or MODEL_CACHE.resolve(strict=True) not in
            snapshot_root.resolve(strict=True).parents):
        raise RuntimeError("snapshot root identity/confinement drift")
    snapshot = cell["snapshot_fingerprint"]
    snapshot_actual = []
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
    for row in records:
        if set(row) != {
                "path", "resolved_path", "bytes", "sha256", "is_symlink"}:
            raise RuntimeError(f"snapshot record schema drift: {row}")
        source = confined(snapshot_root, row["path"])
        if bool(source.is_symlink()) != bool(row["is_symlink"]):
            raise RuntimeError(f"snapshot link drift: {source}")
        resolved = source.resolve(strict=True)
        expected = confined(MODEL_CACHE, row["resolved_path"]).resolve(strict=True)
        try:
            resolved.relative_to(MODEL_CACHE.resolve(strict=True))
        except ValueError as exc:
            raise RuntimeError(f"snapshot target escapes model cache: {source}") from exc
        if (resolved != expected or not resolved.is_file()
                or resolved.stat().st_size != row["bytes"]
                or sha(resolved) != row["sha256"]):
            raise RuntimeError(f"snapshot content/target drift: {source}")
        snapshot_actual.append({
            "path": row["path"], "resolved_path": row["resolved_path"],
            "bytes": resolved.stat().st_size, "sha256": sha(resolved),
            "is_symlink": source.is_symlink(),
            "link_target": os.readlink(source) if source.is_symlink() else None,
        })
    prompt_row = cell["prompt_contract"]
    if set(prompt_row) != {"path", "bytes", "sha256", "combined_sha256"}:
        raise RuntimeError("prompt binding schema drift")
    prompt_path = confined(PACKAGE, prompt_row["path"])
    if (prompt_path.is_symlink() or not prompt_path.is_file()
            or prompt_path.stat().st_size != prompt_row["bytes"]
            or sha(prompt_path) != prompt_row["sha256"]):
        raise RuntimeError("prompt-contract byte drift")
    prompt = load(prompt_path)
    if (prompt.get("combined_sha256") != prompt_row["combined_sha256"]
            or prompt.get("combined_sha256") != canonical({
                key: value for key, value in prompt.items()
                if key != "combined_sha256"
            })
            or prompt.get("cell") != CELL
            or prompt.get("indices") != list(PAPER_INDICES)
            or prompt.get("context_tokens") != 512
            or len(prompt.get("examples", [])) != len(PAPER_INDICES)):
        raise RuntimeError("prompt-contract semantic/digest drift")
    bound_prompt_examples(prompt, PAPER_INDICES)
    recheck = {
        "version": 1, "cell": CELL,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
        "binding_contract_combined_sha256": binding["combined_sha256"],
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

    qjl_import = install_qjl_imports(REPO)
    fingerprint = cell.get("two_bit_native_extension_fingerprint")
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
            "module": row["module"], "path": str(path),
            "bytes": path.stat().st_size, "sha256": sha(path),
        })
    if not loaded:
        raise RuntimeError("empty native extension inventory")
    native = {
        "manifest_sha256": fingerprint["sha256"], "records": loaded,
    }
    return recheck, native, qjl_import


def verify_result_inventory() -> None:
    reviewer_root = (REPO / "reviewer_results").absolute()
    try:
        ROOT.relative_to(reviewer_root)
    except ValueError as exc:
        raise RuntimeError("result root outside reviewer_results") from exc
    cursor = ROOT
    while cursor != reviewer_root:
        if cursor.is_symlink():
            raise RuntimeError(f"symlink result component: {cursor}")
        cursor = cursor.parent
    expected_top = {
        "run.lock", "controller_preflight.json", "controller_collect_event.json",
        "controller_launch_attestation.json", "prompt_manifest.json",
        "source_manifest.json", "provenance.json", "parts",
    }
    actual_top = {path.name for path in ROOT.iterdir()}
    if actual_top != expected_top:
        raise RuntimeError({
            "result_top_inventory": sorted(actual_top),
            "expected": sorted(expected_top),
        })
    for path in ROOT.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"symlink result entry: {path}")
        if (path.name.endswith((".tmp", ".partial", ".incomplete", ".swp"))
                or ".tmp." in path.name):
            raise RuntimeError(f"transient result entry: {path}")
        if path.is_dir() and path != ROOT / "parts":
            raise RuntimeError(f"extra result directory: {path}")


def verify_parent() -> None:
    controller = Path(A.controller_path).resolve(strict=True)
    if controller.is_symlink() or sha(controller) != A.controller_sha:
        raise RuntimeError("controller SHA mismatch")
    if sha(SCRIPT) != A.validator_sha:
        raise RuntimeError("validator self SHA mismatch")
    command = Path(f"/proc/{os.getppid()}/cmdline")
    argv = [
        part.decode(errors="replace")
        for part in command.read_bytes().split(b"\0") if part
    ]
    if str(controller) not in argv:
        raise RuntimeError({"direct_validator_call_forbidden": argv})


def validate_model_events(
        events: Any, binding: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fail closed on model, patch, and QJL projection attestations."""
    if not isinstance(events, list) or len(events) != len(BITS):
        raise RuntimeError("model event inventory mismatch")
    cell = binding["cells"][CELL]
    depth = 32 if FAMILY == "llama" else 36
    manifest = load(REPO / cell["projection_manifest"]["path"])
    manifest_records = {
        (int(row["layer"]), str(row["slot"])): row
        for row in manifest.get("tensors", [])
    }
    expected_keys = {
        (layer, slot) for layer in range(depth)
        for slot in ("qjl", "qjl_initial_layers")
    }
    if (manifest.get("status") != "PASS"
            or manifest.get("version") != 1
            or manifest.get("projection_seed") != 314159
            or manifest.get("expected_tensors") != 2 * depth
            or set(manifest_records) != expected_keys):
        raise RuntimeError("sealed 2-bit projection manifest semantic drift")

    checked = []
    for expected_bits, event in zip(BITS, events):
        if (not isinstance(event, dict)
                or set(event) != {"bits", "event", "seconds", "attestation"}
                or event.get("bits") != expected_bits
                or event.get("event") != "model_loaded"):
            raise RuntimeError("model event schema/order drift")
        seconds = float(event["seconds"])
        if not math.isfinite(seconds) or seconds < 0:
            raise RuntimeError("non-finite model load duration")
        attestation = event.get("attestation")
        if (not isinstance(attestation, dict)
                or set(attestation) != {
                    "bits", "family", "quantizer_protocol",
                    "qwen_source_patch", "projection_restore",
                    "projection_runtime",
                }
                or attestation.get("bits") != expected_bits
                or attestation.get("family") != FAMILY
                or attestation.get("quantizer_protocol")
                != cell["quantizer_protocols"][str(expected_bits)]):
            raise RuntimeError("model attestation identity/protocol drift")

        patch = attestation["qwen_source_patch"]
        if FAMILY == "qwen" and expected_bits == 2:
            old = "value_quant_tokens = value_states_quant.shape[2] * self.group_size"
            new = "value_quant_tokens = value_states_quant.shape[2]"
            expected_patch = {
                "version": 1,
                "source_path": str(REPO.parents[3] / 'qjl_models/qwen3_qjl_collect_data.py'),
                "source_sha256": (
                    "ce1215fd558bd1d5426903fa8db1708a72ea8e7e89ef2370c41be4e5bb796ce9"
                ),
                "old_expression_sha256": hashlib.sha256(old.encode()).hexdigest(),
                "new_expression_sha256": hashlib.sha256(new.encode()).hexdigest(),
                "replacement_count": 1,
                "patched_source_sha256": (
                    "caaa5b6b378082357d5603f56538bd0d918010e1e15c9e4be23f531252749175"
                ),
                "module_name": "qwen3_qjl_collect_data_nominal2_patched_v1",
            }
            if patch != expected_patch:
                raise RuntimeError("Qwen nominal-2 source-patch attestation drift")
        elif patch is not None:
            raise RuntimeError("unexpected Qwen source patch")

        runtime = attestation["projection_runtime"]
        if (not isinstance(runtime, dict)
                or set(runtime) != {
                    "bits", "source", "projection_seed", "records",
                    "records_sha256",
                }
                or runtime.get("bits") != expected_bits
                or runtime.get("source") != (
                    "deterministic_model_constructor" if expected_bits == 4
                    else "sealed_projection_artifacts"
                )
                or runtime.get("projection_seed")
                != (SEED if expected_bits == 4 else 314159)
                or runtime.get("records_sha256")
                != canonical(runtime.get("records"))):
            raise RuntimeError("QJL runtime projection attestation drift")
        runtime_records = {}
        for row in runtime["records"]:
            if (not isinstance(row, dict)
                    or set(row) != {"layer", "slot", "buffers", "tensor_sha256"}
                    or not isinstance(row.get("layer"), int)
                    or row.get("slot") not in ("qjl", "qjl_initial_layers")
                    or not is_sha256(row.get("tensor_sha256"))):
                raise RuntimeError("QJL runtime projection record drift")
            key = (row["layer"], row["slot"])
            if key in runtime_records:
                raise RuntimeError("duplicate QJL runtime projection record")
            dim = (1024 if row["slot"] == "qjl" else 2048)
            if expected_bits == 2:
                dim //= 2
            expected_shapes = {
                "proj_dir": [128, dim],
                "proj_dir_score": [128, dim],
                "proj_dir_quant": [dim, 128],
            }
            buffers = row.get("buffers")
            if not isinstance(buffers, dict) or set(buffers) != set(expected_shapes):
                raise RuntimeError("QJL runtime buffer inventory drift")
            for name, metadata in buffers.items():
                expected_shape = expected_shapes[name]
                expected_stride = (
                    [expected_shape[1], 1] if name != "proj_dir_quant"
                    else [128, 1]
                )
                if (not isinstance(metadata, dict)
                        or set(metadata) != {"shape", "dtype", "stride", "sha256"}
                        or metadata.get("shape") != expected_shape
                        or metadata.get("stride") != expected_stride
                        or metadata.get("dtype") != "torch.float32"
                        or not is_sha256(metadata.get("sha256"))):
                    raise RuntimeError("QJL runtime buffer metadata drift")
            runtime_records[key] = row
        if set(runtime_records) != expected_keys:
            raise RuntimeError("QJL runtime projection cardinality drift")

        restored = attestation["projection_restore"]
        if expected_bits == 4:
            if restored is not None:
                raise RuntimeError("unexpected 4-bit projection restore")
        else:
            if (not isinstance(restored, dict)
                    or set(restored) != {
                        "bits", "source", "projection_seed", "manifest_path",
                        "manifest_sha256", "records", "records_sha256",
                    }
                    or restored.get("bits") != 2
                    or restored.get("source") != "sealed_projection_artifacts"
                    or restored.get("projection_seed") != 314159
                    or restored.get("manifest_path")
                    != cell["projection_manifest"]["path"]
                    or restored.get("manifest_sha256")
                    != cell["projection_manifest"]["sha256"]
                    or restored.get("records_sha256")
                    != canonical(restored.get("records"))):
                raise RuntimeError("QJL sealed projection restore attestation drift")
            restore_records = {}
            for row in restored["records"]:
                if (not isinstance(row, dict)
                        or set(row) != {
                            "layer", "slot", "file", "file_sha256",
                            "tensor_sha256", "buffers",
                        }):
                    raise RuntimeError("QJL restore record schema drift")
                key = (row.get("layer"), row.get("slot"))
                expected = manifest_records.get(key)
                if (expected is None or key in restore_records
                        or row.get("file") != expected.get("file")
                        or row.get("file_sha256") != expected.get("file_sha256")
                        or row.get("tensor_sha256") != expected.get("tensor_sha256")
                        or row.get("buffers") != expected.get("buffers")
                        or row.get("buffers") != runtime_records[key]["buffers"]
                        or row.get("tensor_sha256")
                        != runtime_records[key]["tensor_sha256"]):
                    raise RuntimeError("QJL projection restore/runtime binding drift")
                restore_records[key] = row
            if set(restore_records) != expected_keys:
                raise RuntimeError("QJL projection restore cardinality drift")
        checked.append({
            "bits": expected_bits,
            "runtime_records_sha256": runtime["records_sha256"],
            "restore_records_sha256": (
                None if restored is None else restored["records_sha256"]
            ),
            "qwen_source_patch": patch,
        })
    return checked


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sse = sum(float(row["sse"]) for row in rows)
    target = sum(float(row["target_energy"]) for row in rows)
    dot = sum(float(row["dot"]) for row in rows)
    prediction = sum(float(row["pred_energy"]) for row in rows)
    count = sum(int(row["n_elements"]) for row in rows)
    if min(target, prediction, count) <= 0:
        raise RuntimeError("zero metric denominator")
    return {
        "sse": sse, "target_energy": target, "dot": dot,
        "pred_energy": prediction, "n_elements": count,
        "nmse": sse / target,
        "cosine": dot / math.sqrt(prediction * target),
    }


def bootstrap(by_prompt: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    names = sorted(by_prompt)
    if len(names) < 2:
        point = metric([row for name in names for row in by_prompt[name]])
        return {
            "draws": 0, "seed": SEED,
            "nmse_low": None, "nmse_high": None,
            "cosine_low": None, "cosine_high": None,
            "point_nmse": point["nmse"], "point_cosine": point["cosine"],
        }
    rng = np.random.default_rng(SEED)
    nmse = []
    cosine = []
    for _ in range(BOOTSTRAP_DRAWS):
        selected = rng.integers(0, len(names), size=len(names))
        rows = [
            row for offset in selected
            for row in by_prompt[names[int(offset)]]
        ]
        value = metric(rows)
        nmse.append(value["nmse"])
        cosine.append(value["cosine"])
    point = metric([row for name in names for row in by_prompt[name]])
    return {
        "draws": BOOTSTRAP_DRAWS, "seed": SEED,
        "nmse_low": float(np.quantile(nmse, .025)),
        "nmse_high": float(np.quantile(nmse, .975)),
        "cosine_low": float(np.quantile(cosine, .025)),
        "cosine_high": float(np.quantile(cosine, .975)),
        "point_nmse": point["nmse"], "point_cosine": point["cosine"],
    }


def validate() -> dict[str, Any]:
    verify_parent()
    if not ROOT.is_dir() or ROOT.is_symlink():
        raise FileNotFoundError(ROOT)
    verify_result_inventory()
    binding_path = PACKAGE / "binding_contract.json"
    if (binding_path.is_symlink() or not binding_path.is_file()
            or sha(binding_path) != BINDING_CONTRACT_SHA):
        raise RuntimeError("binding contract SHA mismatch")
    binding = load(binding_path)
    if binding.get("combined_sha256") != canonical({
        key: value for key, value in binding.items() if key != "combined_sha256"
    }):
        raise RuntimeError("binding contract digest mismatch")
    binding_recheck, native_extension, qjl_import = (
        independent_binding_recheck(binding)
    )
    indices = (50,) if A.profile == "smoke" else PAPER_INDICES
    preflight = load(ROOT / "controller_preflight.json")
    launch = load(ROOT / "controller_launch_attestation.json")
    if (preflight.get("status") != "PASS" or launch.get("status") != "COLLECTED"
            or preflight.get("cell") != CELL or launch.get("cell") != CELL
            or preflight.get("profile") != A.profile
            or launch.get("profile") != A.profile
            or preflight.get("results_root") != str(ROOT)
            or launch.get("results_root") != str(ROOT)
            or preflight.get("controller_sha256") != A.controller_sha
            or launch.get("controller_sha256") != A.controller_sha
            or preflight.get("worker_sha256") != A.worker_sha
            or launch.get("worker_sha256") != A.worker_sha
            or preflight.get("validator_sha256") != A.validator_sha
            or launch.get("validator_sha256") != A.validator_sha
            or preflight.get("binding_contract_sha256") != BINDING_CONTRACT_SHA
            or launch.get("binding_contract_sha256") != BINDING_CONTRACT_SHA
            or preflight.get("qjl_import_policy_sha256")
            != sha(PACKAGE / "qjl_import_policy.py")
            or launch.get("qjl_import_policy_sha256")
            != sha(PACKAGE / "qjl_import_policy.py")):
        raise RuntimeError("controller attestation mismatch")
    gpu = preflight.get("gpu", {})
    if (gpu.get("physical_gpu") not in (0, 1, 2, 3)
            or "A100" not in str(gpu.get("name"))
            or gpu.get("utilization_percent") != 0
            or preflight.get("gpu_policy_sha256")
            != sha(PACKAGE / "gpu_policy.py")
            or launch.get("gpu") != gpu
            or any(not app.get("accepted_stale_gpu3_record", False)
                   for app in gpu.get("compute_apps", []))):
        raise RuntimeError("GPU preflight attestation mismatch")
    pmon_rows = gpu.get("pmon_rows")
    if (not isinstance(pmon_rows, list) or len(pmon_rows) != 1
            or len(pmon_rows[0].split()) < 5
            or pmon_rows[0].split()[0] != str(gpu["physical_gpu"])
            or any(token != "-" for token in pmon_rows[0].split()[1:])):
        raise RuntimeError("GPU pmon idle attestation mismatch")
    if (gpu["physical_gpu"] in (0, 1, 2)
            and (gpu.get("memory_used_mib", GPU012_IDLE_MEMORY_MAX_MIB + 1)
                 > GPU012_IDLE_MEMORY_MAX_MIB
                 or gpu.get("utilization_percent",
                            GPU012_IDLE_UTILIZATION_MAX_PERCENT + 1)
                 > GPU012_IDLE_UTILIZATION_MAX_PERCENT
                 or gpu.get("idle_memory_max_mib")
                 != GPU012_IDLE_MEMORY_MAX_MIB
                 or gpu.get("idle_utilization_max_percent")
                 != GPU012_IDLE_UTILIZATION_MAX_PERCENT)):
        raise RuntimeError("GPU0-2 idle threshold attestation mismatch")
    if gpu["physical_gpu"] == 3:
        stale = gpu.get("compute_apps", [])
        if stale:
            if (stale != [{
                    "pid": 2082203, "used_memory_mib": 456,
                    "live": False, "ps_live": False, "cmdline": "",
                    "accepted_stale_gpu3_record": True,
                    }]
                    or gpu.get("uuid")
                    != "GPU-2df9f968-f02f-e487-6694-9581db39da5c"
                    or gpu.get("memory_used_mib") != 465):
                raise RuntimeError("GPU3 stale-record attestation drift")
        elif gpu.get("memory_used_mib", GPU012_IDLE_MEMORY_MAX_MIB + 1) \
                > GPU012_IDLE_MEMORY_MAX_MIB:
            raise RuntimeError("GPU3 unattributed-memory attestation drift")
    collect_event = load(ROOT / "controller_collect_event.json")
    if (collect_event.get("returncode") != 0
            or sha(ROOT / "controller_collect_event.json")
            != launch.get("collect_event_sha256")
            or collect_event.get("label") != "collect"):
        raise RuntimeError("collect event mismatch")
    provenance = load(ROOT / "provenance.json")
    if provenance.get("combined_sha256") != canonical({
        key: value for key, value in provenance.items() if key != "combined_sha256"
    }):
        raise RuntimeError("provenance digest mismatch")
    expected_provenance = {
        "schema_version": SCHEMA_VERSION, "status": "COLLECTED",
        "profile": A.profile, "cell": CELL, "checkpoint": "W0",
        "bits": list(BITS), "methods": list(METHODS), "layers": list(LAYERS),
        "indices": list(indices), "context_tokens": 512,
        "primary_estimand": (
            "frozen_surrogate(z_fp) vs deployed/native cached-QJL "
            "attention output z_quant"
        ),
        "nmse_definition": (
            "sum squared error / sum squared deployed/native output norm"
        ),
        "cosine_definition": "pooled dot / sqrt(pooled energies)",
        "recovery_fine_tuning": False, "trained_state_read": False,
        "worker_sha256": A.worker_sha, "controller_sha256": A.controller_sha,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
    }
    for key, value in expected_provenance.items():
        if provenance.get(key) != value:
            raise RuntimeError(f"provenance mismatch: {key}")
    model_events = validate_model_events(provenance.get("events"), binding)
    prompt_manifest = load(ROOT / "prompt_manifest.json")
    prompt_contract = load(PACKAGE / binding["cells"][CELL]["prompt_contract"]["path"])
    prompt_examples = verify_prompt_manifest(
        prompt_manifest, prompt_contract, indices, A.profile,
        binding["cells"][CELL]["prompt_contract"]["sha256"],
    )
    if (sha(ROOT / "prompt_manifest.json")
            != provenance.get("prompt_manifest_sha256")):
        raise RuntimeError("prompt manifest provenance mismatch")
    source_manifest = load(ROOT / "source_manifest.json")
    expected_source_manifest = {
        "version": 1, "status": "PASS", "cell": CELL,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
        "binding_contract_combined_sha256": binding["combined_sha256"],
        "binding_recheck": binding_recheck,
        "native_extension": native_extension,
        "qjl_import": qjl_import,
    }
    expected_source_manifest["combined_sha256"] = canonical(
        expected_source_manifest
    )
    if (source_manifest != expected_source_manifest
            or sha(ROOT / "source_manifest.json")
            != provenance.get("source_manifest_sha256")):
        raise RuntimeError("source manifest mismatch")
    expected_parts = {
        f"bits{bits}_hotpotqa-{index}.json": {
            "bits": bits, "sequence_id": f"hotpotqa-{index}",
            "dataset_index": index,
        }
        for bits in BITS for index in indices
    }
    expected_files = set(expected_parts)
    parts_dir = ROOT / "parts"
    if not parts_dir.is_dir() or parts_dir.is_symlink():
        raise RuntimeError("parts directory identity mismatch")
    observed_files = {path.name for path in parts_dir.iterdir()}
    if observed_files != expected_files:
        raise RuntimeError({
            "part_inventory": sorted(observed_files),
            "expected": sorted(expected_files),
        })
    prompt_records = {row["sequence_id"]: row for row in prompt_examples}
    all_rows = []
    part_records = []
    seen = set()
    for filename in sorted(expected_files):
        part = load(parts_dir / filename)
        body = {key: value for key, value in part.items() if key != "combined_sha256"}
        expected_part = expected_parts[filename]
        if (set(part) != PART_FIELDS
                or part.get("combined_sha256") != canonical(body)
                or part.get("status") != "PASS" or part.get("cell") != CELL
                or part.get("profile") != A.profile
                or part.get("schema_version") != SCHEMA_VERSION
                or part.get("bits") != expected_part["bits"]
                or part.get("sequence_id") != expected_part["sequence_id"]
                or part.get("dataset_index") != expected_part["dataset_index"]):
            raise RuntimeError(f"part identity mismatch: {filename}")
        prompt = prompt_records.get(expected_part["sequence_id"])
        if (not prompt or part["prompt_sha256"] != prompt["prompt_sha256"]
                or part["target_sha256"] != prompt["target_sha256"]
                or part["gradient_input_sha256"] != prompt["gradient_input_sha256"]
                or part["answer_tokens"] != prompt["answer_tokens"]
                or part["dataset_index"] != prompt["dataset_index"]):
            raise RuntimeError(f"part prompt binding mismatch: {filename}")
        rows = part.get("rows", [])
        expected_keys = [
            (part["bits"], method, layer, part["sequence_id"])
            for method in METHODS for layer in LAYERS
        ]
        observed_keys = []
        for row in rows:
            key = (row.get("bits"), row.get("method"), row.get("layer"),
                   row.get("sequence_id"))
            observed_keys.append(key)
            values = [
                float(row[name])
                for name in ("sse", "target_energy", "dot", "pred_energy")
            ]
            if (not isinstance(row, dict) or set(row) != METRIC_ROW_FIELDS
                    or key in seen or row.get("checkpoint") != "W0"
                    or row.get("cell") != CELL or row.get("context_tokens") != 512
                    or row.get("schema_version") != SCHEMA_VERSION
                    or row.get("dataset_index") != prompt["dataset_index"]
                    or row.get("prompt_sha256") != prompt["prompt_sha256"]
                    or row.get("target_sha256") != prompt["target_sha256"]
                    or not all(math.isfinite(value) for value in values)
                    or row["sse"] < 0 or row["target_energy"] <= 0
                    or row["pred_energy"] <= 0 or int(row["n_elements"]) <= 0):
                raise RuntimeError(f"invalid metric row: {filename}:{key}")
            seen.add(key)
            all_rows.append(row)
        if observed_keys != expected_keys:
            raise RuntimeError(f"row order/cardinality mismatch: {filename}")
        checks = part.get("collector_checks", [])
        if ([row.get("layer") for row in checks] != list(LAYERS)
                or any(set(row) != COLLECTOR_CHECK_FIELDS
                       or row.get("check") != "z_quant_o_proj_hook"
                       for row in checks)):
            raise RuntimeError(f"collector-check inventory: {filename}")
        for row in checks:
            value = float(row["nmse"])
            if not math.isfinite(value) or value < 0 or value > HOOK_NMSE_LIMIT:
                raise RuntimeError(f"collector-check failed: {filename}")
        quantization = part.get("native_quantization", [])
        if ([row.get("layer") for row in quantization] != list(LAYERS)
                or any(set(row) != NATIVE_QUANTIZATION_FIELDS
                       for row in quantization)):
            raise RuntimeError(f"quantization inventory: {filename}")
        for row in quantization:
            values = [float(row[name]) for name in (
                "sse", "target_energy", "relative_error",
            )]
            if (row.get("observed") is not True or not all(
                    math.isfinite(value) for value in values)
                    or min(values) <= 0):
                raise RuntimeError(f"native QJL quantization not observed: {filename}")
        part_records.append({
            "file": filename, "bytes": (parts_dir / filename).stat().st_size,
            "sha256": sha(parts_dir / filename),
            "combined_sha256": part["combined_sha256"],
        })
    expected_row_keys = {
        (bits, method, layer, f"hotpotqa-{index}")
        for bits in BITS for method in METHODS for layer in LAYERS
        for index in indices
    }
    if seen != expected_row_keys:
        raise RuntimeError("global row inventory mismatch")
    aggregates = []
    for bits in BITS:
        for method in METHODS:
            selected = [
                row for row in all_rows
                if row["bits"] == bits and row["method"] == method
            ]
            by_prompt = {}
            for row in selected:
                by_prompt.setdefault(row["sequence_id"], []).append(row)
            point = metric(selected)
            interval = bootstrap(by_prompt)
            aggregates.append({
                "bits": bits, "checkpoint": "W0", "method": method,
                "layers": list(LAYERS), "prompt_count": len(indices),
                "nmse": point["nmse"], "nmse_ci_low": interval["nmse_low"],
                "nmse_ci_high": interval["nmse_high"],
                "cosine": point["cosine"],
                "cosine_ci_low": interval["cosine_low"],
                "cosine_ci_high": interval["cosine_high"],
                "bootstrap_draws": interval["draws"], "bootstrap_seed": SEED,
            })
    validation = {
        "schema_version": SCHEMA_VERSION, "status": "PASS",
        "profile": A.profile, "reportable": A.profile == "paper",
        "cell": CELL, "checkpoint": "W0", "bits": list(BITS),
        "methods": list(METHODS), "layers": list(LAYERS),
        "prompt_count": len(indices), "part_count": len(part_records),
        "row_count": len(all_rows), "aggregates": aggregates,
        "part_inventory": part_records,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
        "binding_recheck_sha256": binding_recheck["combined_sha256"],
        "prompt_manifest_sha256": sha(ROOT / "prompt_manifest.json"),
        "source_manifest_sha256": sha(ROOT / "source_manifest.json"),
        "provenance_sha256": sha(ROOT / "provenance.json"),
        "model_events_sha256": canonical(model_events),
        "calibration_evaluation_split_sha256": canonical(
            binding["cells"][CELL]["calibration_evaluation_split"]
        ),
        "controller_sha256": A.controller_sha,
        "worker_sha256": A.worker_sha,
        "validator_sha256": A.validator_sha,
        "finite": True, "exact_inventory": True, "no_overlap": True,
    }
    validation["combined_sha256"] = canonical(validation)
    return validation


if __name__ == "__main__":
    result = validate()
    atomic(result, ROOT / "validation.json")
    print(json.dumps({
        "status": "PASS", "cell": CELL, "profile": A.profile,
        "validation_sha256": sha(ROOT / "validation.json"),
    }, sort_keys=True))
