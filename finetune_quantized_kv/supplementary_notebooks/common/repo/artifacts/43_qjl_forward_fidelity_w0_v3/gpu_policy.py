#!/usr/bin/env python3
"""Fail-closed physical-GPU address check for controller preflight."""

from __future__ import annotations

import csv
import io
import os
import subprocess
from pathlib import Path
from typing import Any


STALE_GPU3_PID = 2082203
STALE_GPU3_UUID = "GPU-2df9f968-f02f-e487-6694-9581db39da5c"
STALE_GPU3_APP_MEMORY_MIB = 456
STALE_GPU3_TOTAL_MEMORY_MIB = 465
GPU012_IDLE_MEMORY_MAX_MIB = 64
GPU012_IDLE_UTILIZATION_MAX_PERCENT = 0


def _run(*args: str) -> str:
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def _rows(value: str) -> list[list[str]]:
    return [[field.strip() for field in row]
            for row in csv.reader(io.StringIO(value)) if row]


def snapshot(physical_gpu: int) -> dict[str, Any]:
    if physical_gpu not in (0, 1, 2, 3):
        raise RuntimeError(f"physical GPU not authorized: {physical_gpu}")
    query = _rows(_run(
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ))
    matches = [row for row in query if int(row[0]) == physical_gpu]
    if len(matches) != 1 or len(matches[0]) != 5:
        raise RuntimeError({"gpu_address_query": query, "physical_gpu": physical_gpu})
    row = matches[0]
    memory_used_mib = int(row[3])
    utilization_percent = int(row[4])
    if utilization_percent != 0:
        raise RuntimeError({
            "gpu_not_idle": physical_gpu,
            "utilization_percent": utilization_percent,
            "utilization_max_percent": 0,
        })
    if (physical_gpu in (0, 1, 2)
            and (memory_used_mib > GPU012_IDLE_MEMORY_MAX_MIB
                 or utilization_percent > GPU012_IDLE_UTILIZATION_MAX_PERCENT)):
        raise RuntimeError({
            "gpu_not_idle": physical_gpu,
            "memory_used_mib": memory_used_mib,
            "memory_max_mib": GPU012_IDLE_MEMORY_MAX_MIB,
            "utilization_percent": utilization_percent,
            "utilization_max_percent": GPU012_IDLE_UTILIZATION_MAX_PERCENT,
        })
    pmon = _run("nvidia-smi", "pmon", "-i", str(physical_gpu), "-c", "1")
    pmon_rows = [
        " ".join(line.split()) for line in pmon.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if (len(pmon_rows) != 1 or len(pmon_rows[0].split()) < 5
            or pmon_rows[0].split()[0] != str(physical_gpu)
            or any(token != "-" for token in pmon_rows[0].split()[1:])):
        raise RuntimeError({
            "pmon_not_exact_idle_row": pmon_rows,
            "physical_gpu": physical_gpu,
        })
    compute = _rows(_run(
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits",
    ))
    apps = []
    for app in compute:
        if len(app) != 3 or app[0] != row[1]:
            continue
        pid = int(app[1])
        memory = int(app[2])
        proc = Path(f"/proc/{pid}")
        live = proc.exists()
        ps = subprocess.run(
            ["ps", "-p", str(pid), "-o", "pid="], check=False,
            text=True, capture_output=True,
        )
        if ps.returncode not in (0, 1):
            raise RuntimeError({"ps_query_failed": pid, "returncode": ps.returncode})
        ps_live = bool(ps.stdout.strip())
        cmdline = ""
        if live:
            try:
                cmdline = (proc / "cmdline").read_bytes().replace(
                    b"\0", b" ",
                ).decode(errors="replace")
            except OSError:
                cmdline = "<unreadable>"
        stale = (
            physical_gpu == 3 and pid == STALE_GPU3_PID
            and row[1] == STALE_GPU3_UUID
            and memory == STALE_GPU3_APP_MEMORY_MIB and not live and not ps_live
        )
        apps.append({
            "pid": pid, "used_memory_mib": memory, "live": live,
            "ps_live": ps_live,
            "cmdline": cmdline, "accepted_stale_gpu3_record": stale,
        })
    forbidden = [app for app in apps if not app["accepted_stale_gpu3_record"]]
    if forbidden:
        raise RuntimeError({
            "foreign_gpu_process": forbidden, "physical_gpu": physical_gpu,
        })
    if physical_gpu == 3:
        stale = [app for app in apps if app["accepted_stale_gpu3_record"]]
        if len(stale) > 1:
            raise RuntimeError({"multiple_stale_gpu3_records": stale})
        if stale and (memory_used_mib != STALE_GPU3_TOTAL_MEMORY_MIB
                      or row[1] != STALE_GPU3_UUID):
            raise RuntimeError({
                "stale_gpu3_memory_or_uuid_drift": {
                    "memory_used_mib": memory_used_mib,
                    "uuid": row[1], "stale": stale,
                }
            })
        if not stale and memory_used_mib > GPU012_IDLE_MEMORY_MAX_MIB:
            raise RuntimeError({
                "gpu3_unattributed_memory": memory_used_mib,
                "memory_max_mib": GPU012_IDLE_MEMORY_MAX_MIB,
            })
    return {
        "physical_gpu": physical_gpu,
        "uuid": row[1], "name": row[2],
        "memory_used_mib": memory_used_mib,
        "utilization_percent": utilization_percent,
        "idle_memory_max_mib": (
            GPU012_IDLE_MEMORY_MAX_MIB if physical_gpu in (0, 1, 2) else None
        ),
        "idle_utilization_max_percent": (
            GPU012_IDLE_UTILIZATION_MAX_PERCENT
            if physical_gpu in (0, 1, 2) else None
        ),
        "compute_apps": apps,
        "pmon_rows": pmon_rows,
        "pid": os.getpid(),
    }
