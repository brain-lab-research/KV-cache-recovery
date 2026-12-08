#!/usr/bin/env python3
"""One-shot builder for immutable QJL prompt and source-binding contracts.

This is a packaging tool, never a production entry point.  It reads existing
strict-PASS evidence and model/tokenizer caches, and writes only beside itself.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


SEED = 20261105
FOUR_BIT_WORKER = "reviewer_comments/11_4bit_o_projection_probe_v1/run_4bit_o_probe.py"
FOUR_BIT_WORKER_SHA256 = "65ef2803344f0ed7e1d2924cf43018bd1ff848a7bd17d89fa5c225b27e1bca30"
CELLS = {
    "llama_qjl": {
        "family": "llama", "quantizer": "qjl", "layers": [28, 29, 30, 31],
        "snapshot": "models--unsloth--Llama-3.1-8B-Instruct/snapshots/4699cc75b550f9c6f3173fb80f4703b62d946aa5",
        "source": "qjl_models/llama_qjl_collect_data.py",
        "root4": "reviewer_results/34_4bit_llama_qjl_w0_calibration_v1/staging/llama_qjl",
        "depth4": "reviewer_results/17_backward_consistency_4bit_kvo_depth_w0_v2/paper512/llama_qjl",
        "root2": "reviewer_results/26_backward_consistency_2bit_kvo_w0_only_v10_remaining_v1/paper/llama_qjl",
    },
    "qwen_qjl": {
        "family": "qwen", "quantizer": "qjl", "layers": [32, 33, 34, 35],
        "snapshot": "models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554",
        "source": "qjl_models/qwen3_qjl_collect_data.py",
        "root4": "reviewer_results/11_backward_consistency_4bit_o_v1/paper/qwen_qjl",
        "depth4": "reviewer_results/17_backward_consistency_4bit_kvo_depth_w0_v2/paper512/qwen_qjl",
        "root2": "reviewer_results/26_backward_consistency_2bit_kvo_w0_only_v10_remaining_v1/paper/qwen_qjl",
    },
}
METHODS = ("mlp", "lsq")
INDICES = tuple(range(50, 62))
CALIBRATION_INDICES = tuple(range(1000, 1050))


def repo() -> Path:
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".notebook_bundle_root").is_file():
            return candidate
    raise FileNotFoundError("run from KV-cache-recovery")


REPO = repo()
METHODS_ROOT = REPO.parent
PACKAGE = Path(__file__).resolve().parent
MODEL_CACHE = METHODS_ROOT / "models"
DATASET_CACHE = METHODS_ROOT / "datasets"
for key, value in {
    "HF_HOME": METHODS_ROOT / ".hf_home",
    "TRANSFORMERS_CACHE": MODEL_CACHE,
    "HUGGINGFACE_HUB_CACHE": MODEL_CACHE,
    "HF_HUB_CACHE": MODEL_CACHE,
    "HF_DATASETS_CACHE": DATASET_CACHE,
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
    import torch
    value = tensor.detach().cpu().contiguous()
    header = json.dumps(
        {"shape": list(value.shape), "dtype": str(value.dtype)}, sort_keys=True,
    ).encode()
    digest = hashlib.sha256(header)
    digest.update(value.view(torch.uint8).reshape(-1).numpy().tobytes())
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def source_path(relative: str) -> Path:
    value = Path(relative)
    if value.parts and value.parts[0] == "reviewer_comments":
        value = Path("artifacts", *value.parts[1:])
    if value.parts and value.parts[0] in {"finetune_quantized_kv", "kivi_models", "qjl_models"}:
        return REPO.parents[3] / value
    return REPO / value


def record(path: Path, base: Path = REPO) -> dict[str, Any]:
    if base == REPO and not path.absolute().is_relative_to(base.absolute()):
        base = REPO.parents[3]
    resolved = path.resolve(strict=True)
    return {
        "path": str(path.absolute().relative_to(base.absolute())),
        "bytes": resolved.stat().st_size,
        "sha256": sha(resolved),
        "is_symlink": path.is_symlink(),
    }


def atomic_json(value: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def prompt_contracts() -> dict[str, dict[str, Any]]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    raw = load_dataset(
        "THUDM/LongBench", "hotpotqa", split="test",
        cache_dir=str(DATASET_CACHE), trust_remote_code=True,
        download_mode="reuse_dataset_if_exists",
    )
    cache = []
    for entry in raw.cache_files:
        path = Path(entry["filename"]).resolve(strict=True)
        cache.append({
            "relative_path": str(path.relative_to(DATASET_CACHE.resolve())),
            "bytes": path.stat().st_size, "sha256": sha(path),
        })
    output = {}
    for cell, spec in CELLS.items():
        snapshot = MODEL_CACHE / spec["snapshot"]
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        examples = []
        for index in INDICES:
            item = raw[index]
            text = (
                f"Context:\n{item['context']}\n\nQuestion:\n{item['input']}\n\n"
                "Answer concisely from the context."
            )
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=True,
                add_generation_prompt=True, return_tensors="pt",
            ).cpu()[:, -512:]
            answers = item.get("answers", [])
            answer = str(answers[0] if isinstance(answers, list) and answers else answers)
            target = tokenizer(
                answer + (tokenizer.eos_token or ""), add_special_tokens=False,
                return_tensors="pt",
            ).input_ids[:, :32].long()
            if prompt.shape[1] != 512 or target.shape[1] == 0:
                raise RuntimeError({"prompt_contract": cell, "index": index})
            gradient_input = __import__("torch").cat([prompt, target[:, :-1]], dim=1)
            examples.append({
                "sequence_id": f"hotpotqa-{index}", "dataset_index": index,
                "context_tokens": 512, "answer_tokens": int(target.shape[1]),
                "prompt_sha256": tensor_sha(prompt),
                "target_sha256": tensor_sha(target),
                "gradient_input_sha256": tensor_sha(gradient_input),
            })
        contract = {
            "version": 1, "cell": cell, "model_family": spec["family"],
            "dataset": "THUDM/LongBench", "configuration": "hotpotqa",
            "split": "test", "indices": list(INDICES), "context_tokens": 512,
            "continuation_policy": "first answer + EOS, max 32 tokens",
            "tokenizer_snapshot": spec["snapshot"],
            "dataset_fingerprint": str(getattr(raw, "_fingerprint", "")),
            "dataset_cache_files": cache, "examples": examples,
        }
        contract["combined_sha256"] = canonical(contract)
        path = PACKAGE / f"prompt_contract_{cell}.json"
        atomic_json(contract, path)
        output[cell] = {
            "path": path.name, "bytes": path.stat().st_size,
            "sha256": sha(path), "combined_sha256": contract["combined_sha256"],
        }
    return output


def binding_contract(prompts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cells = {}
    common_records = {}
    for cell, spec in CELLS.items():
        root4 = REPO / spec["root4"]
        depth4 = REPO / spec["depth4"]
        root2 = REPO / spec["root2"]
        evidence_paths = [
            depth4 / "validation.json", depth4 / "provenance.json",
            root4 / "calibration/validation.json",
            root4 / "calibration/provenance.json",
            root2 / "validation.json", root2 / "provenance.json",
            root2 / "probe_contract.json",
            root2 / "calibration/validation.json",
            root2 / "calibration/provenance.json",
            root2 / "calibration/source_manifest.json",
            root2 / "calibration/surrogate_manifest.json",
            root2 / "calibration/projection_manifest.json",
        ]
        for path in evidence_paths:
            payload = load(path)
            if path.name == "validation.json" and payload.get("status") != "PASS":
                raise RuntimeError(f"non-PASS binding: {path}")
        depth_provenance = load(depth4 / "provenance.json")
        root4_provenance = load(root4 / "calibration/provenance.json")
        root2_calibration_provenance = load(
            root2 / "calibration/provenance.json"
        )
        four_bit_worker = source_path(FOUR_BIT_WORKER)
        if (sha(four_bit_worker) != FOUR_BIT_WORKER_SHA256
                or root4_provenance.get("script_sha256")
                != FOUR_BIT_WORKER_SHA256):
            raise RuntimeError(f"4-bit worker/seed provenance drift: {cell}")
        if (root4_provenance.get("config", {}).get("calibration_indices")
                != list(CALIBRATION_INDICES)
                or root2_calibration_provenance.get("config", {}).get(
                    "calibration_indices"
                ) != list(CALIBRATION_INDICES)
                or set(CALIBRATION_INDICES) & set(INDICES)):
            raise RuntimeError(f"calibration/evaluation split drift: {cell}")
        if tuple(depth_provenance.get("trainable_layers", [])) != tuple(spec["layers"]):
            raise RuntimeError(f"4-bit layer binding mismatch: {cell}")
        source_manifest = load(root2 / "calibration/source_manifest.json")
        identity = source_manifest.get("identity", {})
        snapshot = identity.get("snapshot_fingerprint", {})
        if not snapshot.get("files") or not snapshot.get("sha256"):
            raise RuntimeError(f"missing model snapshot binding: {cell}")
        surrogate_records = {4: {}, 2: {}}
        for bits, surrogate_root in (
            (4, root4 / "calibration/surrogates"),
            (2, root2 / "calibration/surrogates"),
        ):
            for method in METHODS:
                surrogate_records[bits][method] = {}
                for layer in spec["layers"]:
                    path = surrogate_root / f"{method}_layer_{layer}.pt"
                    surrogate_records[bits][method][str(layer)] = record(path)
        expected4 = depth_provenance.get("source_identity", {}).get("surrogates")
        observed4 = {
            method: {
                str(layer): surrogate_records[4][method][str(layer)]["sha256"]
                for layer in spec["layers"]
            } for method in METHODS
        }
        if expected4 != observed4:
            raise RuntimeError(f"4-bit strict provenance/surrogate mismatch: {cell}")
        provenance2 = load(root2 / "provenance.json")
        if tuple(provenance2.get("target_layers", []))[-4:] != tuple(spec["layers"]):
            raise RuntimeError(f"2-bit layer binding mismatch: {cell}")
        surrogate_manifest2 = load(root2 / "calibration/surrogate_manifest.json")
        if (surrogate_manifest2.get("status") != "PASS"
                or surrogate_manifest2.get("combined_sha256") != canonical({
                    key: value for key, value in surrogate_manifest2.items()
                    if key != "combined_sha256"
                })):
            raise RuntimeError(f"2-bit surrogate manifest digest mismatch: {cell}")
        manifest_records2 = {
            (row.get("method"), int(row.get("layer"))): row
            for row in surrogate_manifest2.get("records", [])
        }
        for method in METHODS:
            for layer in spec["layers"]:
                row = manifest_records2.get((method, layer))
                artifact = surrogate_records[2][method][str(layer)]
                if (not row or row.get("file") != f"{method}_layer_{layer}.pt"
                        or row.get("file_sha256") != artifact["sha256"]
                        or int(row.get("bytes", -1)) != artifact["bytes"]):
                    raise RuntimeError(
                        f"2-bit strict manifest/surrogate mismatch: "
                        f"{cell}/{method}/{layer}"
                    )
        projection_manifest = load(root2 / "calibration/projection_manifest.json")
        projection_records = []
        for entry in projection_manifest.get("tensors", []):
            path = root2 / "calibration" / entry["file"]
            if sha(path) != entry["file_sha256"]:
                raise RuntimeError(f"projection artifact drift: {path}")
            projection_records.append(record(path))
        model_source = source_path(spec["source"])
        evidence = [record(path) for path in evidence_paths]
        source_records = [record(model_source), record(four_bit_worker)]
        for executable in identity.get("executable_fingerprint", {}).get("files", []):
            path = source_path(executable["path"])
            if sha(path) != executable["sha256"] or path.stat().st_size != executable["bytes"]:
                raise RuntimeError(f"executable closure drift: {path}")
            source_records.append(record(path))
        source_records = list({row["path"]: row for row in source_records}.values())
        cells[cell] = {
            **spec, "seed": SEED, "prompt_contract": prompts[cell],
            "root4": str(root4.relative_to(REPO)),
            "depth4": str(depth4.relative_to(REPO)),
            "root2": str(root2.relative_to(REPO)),
            "evidence": evidence, "sources": source_records,
            "surrogates": surrogate_records,
            "projection_manifest": record(root2 / "calibration/projection_manifest.json"),
            "projection_artifacts": projection_records,
            "snapshot_root": spec["snapshot"],
            "snapshot_fingerprint": snapshot,
            "two_bit_executable_fingerprint": identity.get("executable_fingerprint"),
            "two_bit_native_extension_fingerprint": identity.get("native_extension_fingerprint"),
            "four_bit_qjl_projection_binding": {
                "materialization": "model_constructor_global_torch_rng_v1",
                "torch_seed": SEED,
                "historical_worker_path": FOUR_BIT_WORKER,
                "historical_worker_sha256": FOUR_BIT_WORKER_SHA256,
                "regular_sketch_dim": 1024,
                "initial_sketch_dim": 2048,
                "initial_layers_count": 16,
                "buffers": ["proj_dir", "proj_dir_score", "proj_dir_quant"],
                "runtime_fingerprint_required": True,
            },
            "calibration_evaluation_split": {
                "calibration_dataset": "GSM8K train",
                "calibration_indices": list(CALIBRATION_INDICES),
                "evaluation_dataset": "LongBench HotpotQA test",
                "evaluation_indices": list(INDICES),
                "disjoint": True,
                "four_bit_calibration_provenance_sha256": sha(
                    root4 / "calibration/provenance.json"
                ),
                "two_bit_calibration_provenance_sha256": sha(
                    root2 / "calibration/provenance.json"
                ),
            },
            "quantizer_protocols": {
                "4": {
                    "nominal_bits": 4,
                    "key_sketch_dim_general": 1024,
                    "key_sketch_dim_first_16": 2048,
                    "value_bits": 4,
                    "group_size": 32,
                    "buffer_size": 64,
                    "outliers_general": 0,
                    "outliers_initial": 0,
                },
                "2": {
                    "nominal_bits": 2,
                    "key_sketch_dim_general": 512,
                    "key_sketch_dim_first_16": 1024,
                    "value_bits": 2,
                    "group_size": 32,
                    "buffer_size": 64,
                    "outliers_general": 0,
                    "outliers_initial": 0,
                    "projection_seed": 314159,
                },
            },
        }
        common_records[cell] = {
            "model_source_sha256": sha(model_source),
            "snapshot_manifest_sha256": snapshot["sha256"],
        }
    contract = {
        "version": 1, "status": "SEALED", "checkpoint": "W0",
        "bits": [4, 2], "methods": list(METHODS), "cells": cells,
        "common_summary": common_records,
        "metric_contract": {
            "primary_estimand": "frozen_surrogate(z_fp) vs deployed/native cached attention output z_quant",
            "nmse": "sum squared error / sum squared deployed/native output norm",
            "cosine": "pooled dot / sqrt(pooled energies)",
            "bootstrap": "prompt bootstrap 95% CI, 2000 draws, seed 20261105",
        },
    }
    contract["combined_sha256"] = canonical(contract)
    return contract


def main() -> None:
    prompts = prompt_contracts()
    contract = binding_contract(prompts)
    path = PACKAGE / "binding_contract.json"
    atomic_json(contract, path)
    print(json.dumps({
        "status": "SEALED", "binding_contract_sha256": sha(path),
        "binding_contract_combined_sha256": contract["combined_sha256"],
        "prompt_contracts": prompts,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
