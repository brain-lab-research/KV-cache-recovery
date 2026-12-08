"""Sequence the NB01 forward measurement, with at most one base model staged."""
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

REPO = Path(__file__).resolve().parents[2]
COMMENTS = REPO / "artifacts"
FAMILY_SPEC = COMMENTS / "43_qjl_forward_fidelity_w0_v3/binding_contract.json"
QWEN_KIVI = COMMENTS / "40_fullgrid_forward_fidelity_w0_v3/binding_contract.json"
LLAMA_KIVI = COMMENTS / "33_paired_forward_fidelity_w0_v6/source_records_contract.json"
MODEL_CACHE = REPO.parent / "models"
PROJECT_PYTHON = Path("/app/app_cp/app/llm-compression/.venv/bin/python")
FORWARD = Path(__file__).with_name("nb01_measure_forward.py")

def read(path):
    return json.loads(path.read_bytes())

def snapshot_gpu(gpu):
    if gpu != 3:
        raise ValueError("NB01 uses physical GPU3")
    query = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid,memory.free,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    if query[0] != "GPU-2df9f968-f02f-e487-6694-9581db39da5c" or int(query[1]) < 40000 or int(query[2]) != 0:
        raise RuntimeError(f"GPU3 currently unavailable: {query}")
    apps = subprocess.check_output(["nvidia-smi","-i","3","--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"],text=True).splitlines()
    pmon = subprocess.check_output(["nvidia-smi","pmon","-i","3","-c","1"],text=True)
    active = {int(line.split()[1]) for line in pmon.splitlines()
              if line.strip() and not line.strip().startswith("#") and line.split()[1].isdigit()}
    notebook_pid = 4040875
    # Host docker top and Jupyter sessions identify this allocation as this exact NB01 kernel.
    kernel = Path("/proc/1687073/cmdline")
    for line in apps:
        pid, mem = map(int,line.split(","))
        if pid == 2082203 and mem == 456 and pid not in active and not Path("/proc/2082203").exists():
            continue
        if (pid == notebook_pid and mem <= 16000 and kernel.is_file() and
                b"kernel-1aa6f9a0-77c5-460b-a868-50e590d59649.json" in kernel.read_bytes()):
            continue
        raise RuntimeError(f"Foreign or changed allocation on GPU3: {pid}, {mem} MiB")
    if active - {notebook_pid}:
        raise RuntimeError(f"Unexpected live GPU3 PID: {active}")
    return {"physical_gpu":3,"uuid":query[0],"free_mib":int(query[1]),"pmon":pmon,"apps":apps}

def checked_input(stack, workspace, item, key, existing):
    path = workspace
    path.parent.mkdir(parents=True, exist_ok=True)
    if existing.is_file():
        with existing.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Local input checksum mismatch: {existing}")
        path.symlink_to(existing.resolve())
        return
    # Anonymous memory is automatically released when the owning descriptors close.
    f = stack.enter_context(os.fdopen(os.memfd_create(path.name), "w+b"))
    stack.fds.append(f.fileno())
    endpoint = os.environ.get("NB01_S3_ENDPOINT")
    if endpoint:
        import boto3
        client = boto3.client("s3", endpoint_url=endpoint)
        bucket = os.environ.get("NB01_S3_BUCKET", "search")
        prefix = os.environ.get("NB01_S3_PREFIX", "reviewer_results_kv_paper")
    else:
        sys.path.insert(0, "/app/.reviewer-results-s3-aab1bgil")
        from transfer import S as client, P as prefix, B as bucket
    client.download_fileobj(bucket, prefix.rstrip("/") + "/" + key, f)
    f.flush()
    f.seek(0)
    if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
        raise ValueError(f"Archive input checksum mismatch: {key}")
    f.seek(0)
    path.symlink_to(f"/proc/self/fd/{f.fileno()}")

def stage_base(stack, workspace, spec):
    snap = workspace / "snapshot"
    for entry in spec["snapshot_fingerprint"]["files"]:
        blob = entry["resolved_path"]
        checked_input(stack, snap / entry["path"], entry, "models/" + blob, MODEL_CACHE / blob)
    return snap

def stage_calibration(stack, temp, cell, bits, spec):
    family = cell.split("_")[0]
    layers = range(28, 32) if family == "llama" else range(32, 36)
    if cell == "llama_kivi":
        recs = {row["label"]: row for row in read(LLAMA_KIVI)["records"]}
        params = [(method, layer, recs[f"{bits}b_{method}_{layer}"])
                  for method in ("mlp", "lsq") for layer in layers]
    else:
        params = [(method, layer, spec["surrogates"][str(bits)][method][str(layer)])
                  for method in ("mlp", "lsq") for layer in layers]
    items = [(temp / f"{method}_{layer}.pt", item) for method, layer, item in params]
    if cell.endswith("qjl") and bits == 2:
        items.extend((temp / "projections" / Path(item["path"]).name, item)
                     for item in spec["projection_artifacts"])
    for dest, item in items:
        key = Path(item["path"]).relative_to("reviewer_results").as_posix()
        checked_input(stack, dest, item, key, REPO / item["path"])

def run(gpu, output):
    output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(REPO).free < 25 * 2**30:
        raise RuntimeError("Less than 25 GiB free on /app")
    with (REPO / ".runtime" / f"nb01-forward-gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snap = snapshot_gpu(gpu)
        (output / "launch.json").write_text(json.dumps(snap, indent=2))
        for family in ("llama", "qwen"):
            family_spec = read(FAMILY_SPEC)["cells"][family + "_qjl"]
            with tempfile.TemporaryDirectory(dir=output, prefix="inputs-") as temp, ExitStack() as shared:
                shared.fds = []
                path = Path(temp)
                print(f"Preparing {family} model", flush=True)
                snapshot = stage_base(shared, path, family_spec)
                for quantizer in ("kivi", "qjl"):
                    cell = family + "_" + quantizer
                    spec = (read(QWEN_KIVI)["cells"][cell] if cell == "qwen_kivi" else family_spec)
                    destination = output / cell
                    destination.mkdir()
                    (destination / "parts").mkdir()
                    for bits in (4, 2):
                        tmp_cuda = path / "runtime"
                        tmp_cuda.mkdir(exist_ok=True)
                        with tempfile.TemporaryDirectory(dir=path) as inputs, ExitStack() as current:
                            current.fds = []
                            print(f"Preparing {cell} {bits}-bit", flush=True)
                            stage_calibration(current, Path(inputs), cell, bits, spec)
                            snapshot_gpu(gpu)
                            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1",
                                       HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                                       TMPDIR=str(tmp_cuda), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                       PYTHON_EGG_CACHE=str(tmp_cuda / "eggs"), XDG_CACHE_HOME=str(tmp_cuda / "cache"),
                                       TRITON_CACHE_DIR=str(tmp_cuda / "triton"), CUDA_CACHE_PATH=str(tmp_cuda / "cuda"),
                                       HF_HOME=str(tmp_cuda / "hf"), HF_MODULES_CACHE=str(REPO.parent / "modules"),
                                       OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
                            command = [str(PROJECT_PYTHON), "-B", str(FORWARD), cell, str(bits),
                                       str(snapshot), inputs, str(destination)]
                            print(f"Forward {cell} {bits}-bit", flush=True)
                            subprocess.run(command, check=True, cwd=REPO, env=env,
                                           pass_fds=tuple(shared.fds + current.fds))
                    files = sorted((destination / "parts").glob("*.json"))
                    if len(files) != 24:
                        raise RuntimeError(f"Incomplete prompt inventory: {cell}")
                    layers = [28,29,30,31] if family == "llama" else [32,33,34,35]
                    for f in files:
                        row = read(f)
                        assert f.name == f"bits{row['bits']}_{row['sequence_id']}.json"
                        assert row["status"]=="PASS" and row["cell"]==cell
                        assert {(v["layer"],v["method"]) for v in row["rows"]} == {
                            (layer,method) for layer in layers for method in ("mlp","lsq")}
                    (destination / "validation.json").write_text(json.dumps(dict(
                        status="PASS", validation="notebook forward and inventory checks", cell=cell,
                        layers=layers, profile="paper", reportable=True, bits=[4,2], prompt_count=12)))
                    print(f"Complete: {cell}", flush=True)
    (output / "complete.json").write_text(json.dumps({"status":"PASS","cells":4,"bit_widths":[4,2]}))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.gpu, args.output)
