#!/usr/bin/env python3
"""Fail-closed Python-package bootstrap for the bound QJL sources."""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import json
import os
import sys
import types
from pathlib import Path
from typing import Any


QJL_SUBMODULES = ("new_pack", "matmul", "qjl_kernel")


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


def install_qjl_imports(repo: Path) -> dict[str, Any]:
    """Install an explicit namespace package before native-egg discovery.

    The QJL tree intentionally has no ``qjl_kernel/__init__.py`` while the
    native extension distribution also exports a top-level ``qjl_kernel``
    module. Ordinary path search can therefore select the extension module
    and make ``qjl_kernel.new_pack`` impossible to import. We preseed the
    bound source directory as the package, then expose the bound extension
    eggs only for their top-level CUDA modules.
    """
    repo = repo.resolve(strict=True)
    models_root = repo.parents[3] / 'qjl_models'
    kernel_root = models_root / "qjl_kernel"
    workers_root = repo / "artifacts/25_2bit_kvo_w0_only_v10/workers"
    finetune_root = repo.parents[2]
    for path in (models_root, kernel_root, workers_root, finetune_root):
        if not path.is_dir() or path.is_symlink():
            raise RuntimeError(f"QJL import root identity mismatch: {path}")
    unsafe = {str(kernel_root), str(kernel_root / "dist")}
    observed_unsafe = [entry for entry in sys.path if entry in unsafe]
    if observed_unsafe:
        raise RuntimeError({"unsafe_qjl_import_path": observed_unsafe})
    if "qjl_kernel" in sys.modules:
        module = sys.modules["qjl_kernel"]
        raise RuntimeError({
            "preexisting_qjl_kernel": getattr(module, "__file__", None),
            "package_path": list(getattr(module, "__path__", [])),
        })

    safe_roots = (repo, models_root, finetune_root, workers_root)
    for path in reversed(safe_roots):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    package = types.ModuleType("qjl_kernel")
    package.__package__ = "qjl_kernel"
    package.__path__ = [str(kernel_root)]
    package.__file__ = None
    package.__spec__ = importlib.machinery.ModuleSpec(
        "qjl_kernel", loader=None, is_package=True,
    )
    package.__spec__.submodule_search_locations = [str(kernel_root)]
    sys.modules["qjl_kernel"] = package

    eggs = sorted((kernel_root / "dist").glob("*.egg"))
    if not eggs or any(path.is_symlink() or not path.is_file() for path in eggs):
        raise RuntimeError("bound QJL extension egg inventory mismatch")
    for path in reversed(eggs):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    records = []
    for name in QJL_SUBMODULES:
        expected = (kernel_root / f"{name}.py").resolve(strict=True)
        if expected.parent != kernel_root or expected.is_symlink():
            raise RuntimeError(f"QJL source-module identity mismatch: {expected}")
        module = importlib.import_module(f"qjl_kernel.{name}")
        observed = Path(module.__file__).resolve(strict=True)
        if observed != expected:
            raise RuntimeError({
                "QJL source-module shadowing": name,
                "expected": str(expected), "observed": str(observed),
            })
        records.append({
            "module": f"qjl_kernel.{name}",
            "path": str(expected.relative_to(repo.parents[3])),
            "bytes": expected.stat().st_size,
            "sha256": sha(expected),
        })
    if (sys.modules.get("qjl_kernel") is not package
            or list(package.__path__) != [str(kernel_root)]):
        raise RuntimeError("QJL package identity drift after import")
    attestation = {
        "version": 1,
        "mode": "preseeded_bound_namespace_package",
        "package": "qjl_kernel",
        "package_root": str(kernel_root.relative_to(repo.parents[3])),
        "safe_roots": [os.path.relpath(path, repo)
                       for path in safe_roots],
        "extension_eggs": [str(path.relative_to(repo.parents[3])) for path in eggs],
        "records": records,
    }
    attestation["combined_sha256"] = canonical(attestation)
    return attestation
