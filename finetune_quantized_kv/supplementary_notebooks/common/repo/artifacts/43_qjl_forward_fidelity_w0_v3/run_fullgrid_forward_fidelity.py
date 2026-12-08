#!/usr/bin/env python3
"""SHA-pinned controller for symmetric Llama3/Qwen3 QJL W0 fidelity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CELLS = ("llama_qjl", "qwen_qjl")
MINIMUM_FREE_BYTES = 105 * 1024 ** 3
EXPECTED_INTERPRETER = Path("/app/app_cp/app/llm-compression/.venv/bin/python")
WORKER_SHA = "271f89dbb4702e4abe64da5ae7ba27e1af8e42d33854ea51e54eec13a9bc8864"
VALIDATOR_SHA = "9b6f5f9bbc2c60c175cf9b766b765ed5b70168910646d6b7092797ad2c972ccc"
GPU_POLICY_SHA = "1acd4744bb9df5ce1c9502678e47071061da13e4463be0315c75973f39c8792f"
QJL_IMPORT_POLICY_SHA = "6c6e6572cfdceba645bf7e982659ed9296431ccc3562867ca6dea13b44744eb5"
BINDING_CONTRACT_SHA = "ee0e30e0a175f21e1ba60dc209c73a49c47fc3c96e3dd45d7271a348a205ce44"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True, type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--profile", required=True, choices=("smoke", "paper"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--phase", default="all", choices=("collect", "validate", "all"))
    return parser.parse_args()


A = parse_args()


def find_repo() -> Path:
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".notebook_bundle_root").is_file():
            return candidate
    raise FileNotFoundError("run from KV-cache-recovery")


REPO = find_repo()
RESULTS = Path(A.results_root).absolute()
HERE = Path(__file__).resolve().parent
CONTROLLER = Path(__file__).resolve()
WORKER = HERE / "worker_collect.py"
VALIDATOR = HERE / "worker_validate.py"
GPU_POLICY = HERE / "gpu_policy.py"
QJL_IMPORT_POLICY = HERE / "qjl_import_policy.py"
BINDING = HERE / "binding_contract.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def assert_package() -> None:
    if (not Path(sys.argv[0]).is_absolute()
            or Path(sys.argv[0]).resolve() != CONTROLLER):
        raise RuntimeError(f"controller must be launched by absolute path: {sys.argv[0]}")
    if (Path(sys.executable).absolute() != EXPECTED_INTERPRETER
            or not sys.dont_write_bytecode):
        raise RuntimeError(
            f"project venv with -B required: {sys.executable}"
        )
    expected = {
        WORKER: WORKER_SHA, VALIDATOR: VALIDATOR_SHA,
        GPU_POLICY: GPU_POLICY_SHA, BINDING: BINDING_CONTRACT_SHA,
        QJL_IMPORT_POLICY: QJL_IMPORT_POLICY_SHA,
    }
    for path, digest in expected.items():
        if not path.is_file() or path.is_symlink() or sha(path) != digest:
            raise RuntimeError(f"sealed package mismatch: {path}")


def assert_result_path() -> None:
    try:
        RESULTS.relative_to((REPO / "reviewer_results").absolute())
    except ValueError as exc:
        raise RuntimeError("results root outside reviewer_results") from exc
    cursor = RESULTS
    while cursor != (REPO / "reviewer_results").absolute():
        if cursor.exists() and cursor.is_symlink():
            raise RuntimeError(f"symlink result component: {cursor}")
        cursor = cursor.parent


def gpu_snapshot() -> dict[str, Any]:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from gpu_policy import snapshot
    return snapshot(A.gpu)


def run_child(script: Path, tail: list[str], label: str) -> dict[str, Any]:
    started = time.time()
    command = [sys.executable, "-B", str(script), *tail,
               "--controller-path", str(CONTROLLER),
               "--controller-sha", sha(CONTROLLER)]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    event = {
        "label": label, "argv": command, "started_unix": started,
        "finished_unix": time.time(), "returncode": completed.returncode,
        "stdout": completed.stdout, "stderr": completed.stderr,
    }
    atomic_json(event, RESULTS / f"controller_{label}_event.json")
    if completed.returncode:
        raise RuntimeError(event)
    return event


def collect() -> None:
    if RESULTS.exists():
        raise RuntimeError(f"fresh destination required: {RESULTS}")
    free = shutil.disk_usage(REPO).free
    if free < MINIMUM_FREE_BYTES:
        raise RuntimeError({
            "disk_boundary": free, "minimum_free_bytes": MINIMUM_FREE_BYTES,
        })
    gpu = gpu_snapshot()
    RESULTS.mkdir(parents=True)
    controller_sha = sha(CONTROLLER)
    preflight = {
        "status": "PASS", "cell": A.cell, "profile": A.profile,
        "results_root": str(RESULTS), "free_bytes": free,
        "minimum_free_bytes": MINIMUM_FREE_BYTES,
        "gpu": gpu, "controller_sha256": controller_sha,
        "worker_sha256": WORKER_SHA, "validator_sha256": VALIDATOR_SHA,
        "gpu_policy_sha256": GPU_POLICY_SHA,
        "qjl_import_policy_sha256": QJL_IMPORT_POLICY_SHA,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
    }
    atomic_json(preflight, RESULTS / "controller_preflight.json")
    run_child(WORKER, [
        "--gpu", str(A.gpu), "--cell", A.cell, "--profile", A.profile,
        "--results-root", str(RESULTS), "--worker-sha", WORKER_SHA,
    ], "collect")
    launch = {
        "status": "COLLECTED", "cell": A.cell, "profile": A.profile,
        "results_root": str(RESULTS), "gpu": gpu,
        "controller_sha256": controller_sha, "worker_sha256": WORKER_SHA,
        "validator_sha256": VALIDATOR_SHA,
        "qjl_import_policy_sha256": QJL_IMPORT_POLICY_SHA,
        "binding_contract_sha256": BINDING_CONTRACT_SHA,
        "collect_event_sha256": sha(RESULTS / "controller_collect_event.json"),
    }
    atomic_json(launch, RESULTS / "controller_launch_attestation.json")


def validate() -> None:
    if not RESULTS.is_dir() or RESULTS.is_symlink():
        raise FileNotFoundError(RESULTS)
    run_child(VALIDATOR, [
        "--cell", A.cell, "--profile", A.profile,
        "--results-root", str(RESULTS),
        "--worker-sha", WORKER_SHA, "--validator-sha", VALIDATOR_SHA,
    ], "validate")
    validation = json.loads((RESULTS / "validation.json").read_text())
    if validation.get("status") != "PASS":
        raise RuntimeError("strict validation did not PASS")


def main() -> None:
    assert_package()
    assert_result_path()
    if A.phase in ("collect", "all"):
        collect()
    if A.phase in ("validate", "all"):
        validate()
    print(json.dumps({
        "status": "PASS", "cell": A.cell, "profile": A.profile,
        "phase": A.phase, "results_root": str(RESULTS),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
