"""Controller-only sequential GPU3 execution with immutable run roots."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,sys,tempfile,time,traceback
from pathlib import Path
from contextlib import ExitStack

REPO=Path(os.environ.get('KV_REPO','/app/app_cp/app/llm-compression/src/techniques/kv_cache/methods/KV-cache-recovery'))
SUPPORT=REPO/'artifacts/support';sys.path.insert(0,str(SUPPORT))
import nb01_sequential_forward as archive
import nb08f_report
PACKAGE=Path(__file__).parent
UUID='GPU-2df9f968-f02f-e487-6694-9581db39da5c'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inventory():
    manifest=json.loads((PACKAGE/'manifest.json').read_text())
    for name,digest in manifest.items():assert sha(PACKAGE/name)==digest,('package changed',name)
    deps=json.loads((PACKAGE/'dependencies.json').read_text())
    for name,digest in deps.items():assert sha(REPO/name)==digest,('dependency changed',name)
    return sha(PACKAGE/'manifest.json')
class _UtilizationSettling(Exception):pass

def _preflight_once():
    query=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    assert query[0]==UUID and int(query[1])<600,query
    apps=subprocess.check_output(['nvidia-smi','-i','3','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines()
    pmon=subprocess.check_output(['nvidia-smi','pmon','-i','3','-c','1'],text=True)
    active={int(line.split()[1]) for line in pmon.splitlines() if line.strip() and not line.strip().startswith('#') and line.split()[1].isdigit()}
    assert not active,('live GPU3 processes',active)
    for row in apps:
        pid,mem=map(int,row.split(','));assert pid==2082203 and mem==456 and not Path(f'/proc/{pid}').exists(),row
    if int(query[2])!=0:raise _UtilizationSettling(query)
    free=shutil.disk_usage(REPO).free;assert free>=25*2**30,('disk reserve',free)
    return dict(uuid=UUID,query=query,apps=apps,pmon=pmon,disk_free_bytes=free,controller_pid=os.getpid())
def preflight():
    # PID/UUID/memory checks always run; only NVML's lagging utilization may settle.
    for attempt in range(20):
        try:return _preflight_once()
        except _UtilizationSettling as e:
            if attempt==19:raise RuntimeError('NVML utilization remained nonzero despite no live GPU process') from e
            print('Waiting for NVML utilization to settle after a verified process exit',flush=True)
            time.sleep(0.5)

def run_command(command,log,env,fds=()):
    with log.open('w') as f:
        child=subprocess.Popen(command,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,pass_fds=tuple(fds))
        (log.with_suffix('.launch.json')).write_text(json.dumps(dict(controller_pid=os.getpid(),child_pid=child.pid,command=command,package_manifest_sha256=inventory(),gpu=preflight_identity),indent=2))
        rc=child.wait()
    (log.with_suffix('.exit.json')).write_text(json.dumps(dict(returncode=rc,pid=child.pid)))
    if rc:raise RuntimeError(f'{log.name} exited {rc}; see immutable log {log}')
def main():
    global preflight_identity
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    root=a.output;root.mkdir(parents=True,exist_ok=False)
    def status(stage,**kwargs):
        p=root/'controller_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs),indent=2));t.replace(p)
    runtime=root/'runtime';runtime.mkdir()
    env=dict(os.environ,KV_REPO=str(REPO),CUDA_VISIBLE_DEVICES='3',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
             HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(runtime/'hf'),TMPDIR=str(runtime),
             PYTHON_EGG_CACHE=str(runtime/'eggs'),XDG_CACHE_HOME=str(runtime/'cache'),TRITON_CACHE_DIR=str(runtime/'triton'),CUDA_CACHE_PATH=str(runtime/'cuda'),
             HF_MODULES_CACHE=str(REPO.parent/'modules'),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(PACKAGE)+':'+str(SUPPORT))
    # Every persistent cache and temporary directory belongs to this run under /app.
    redirected={
        'TMPDIR':'tmp','TMP':'tmp','TEMP':'tmp',
        'XDG_CONFIG_HOME':'config','XDG_CACHE_HOME':'cache','XDG_DATA_HOME':'data','XDG_STATE_HOME':'state',
        'TORCH_HOME':'torch','TORCH_EXTENSIONS_DIR':'torch_extensions','TORCHINDUCTOR_CACHE_DIR':'torchinductor',
        'TRITON_CACHE_DIR':'triton','CUDA_CACHE_PATH':'cuda','NUMBA_CACHE_DIR':'numba',
        'MPLCONFIGDIR':'matplotlib','IPYTHONDIR':'ipython','JUPYTER_RUNTIME_DIR':'jupyter_runtime',
        'JUPYTER_CONFIG_DIR':'jupyter_config','JUPYTER_DATA_DIR':'jupyter_data',
        'HF_HOME':'hf','HF_HUB_CACHE':'hf/hub','HUGGINGFACE_HUB_CACHE':'hf/hub',
        'HF_ASSETS_CACHE':'hf/assets','HF_DATASETS_CACHE':'hf/datasets','TRANSFORMERS_CACHE':'hf/transformers',
        'PYTHON_EGG_CACHE':'eggs','PYTHONPYCACHEPREFIX':'pycache',
        'VLLM_CONFIG_ROOT':'vllm_config','VLLM_CACHE_ROOT':'vllm_cache',
    }
    for key,relative in redirected.items():
        dest=runtime/relative;dest.mkdir(parents=True,exist_ok=True);env[key]=str(dest)
    env['VLLM_NO_USAGE_STATS']='1';env['DO_NOT_TRACK']='1';env['HF_HUB_DISABLE_TELEMETRY']='1'
    (root/'filesystem_path_policy.json').write_text(json.dumps(dict(write_root='/app',redirected={key:env[key] for key in redirected},model_storage='anonymous RAM descriptors, released on family exit',python_bytecode_writes=False),indent=2))
    try:
        with (REPO/'.runtime/nb01-forward-gpu3.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            preflight_identity=preflight();binding=inventory()
            (root/'launch.json').write_text(json.dumps(dict(**preflight_identity,package_manifest_sha256=binding),indent=2))
            specs=archive.read(archive.FAMILY_SPEC)['cells']
            status('load_frozen_prompt_selection')
            shutil.copyfile(PACKAGE/'selection.json',root/'selection.json')
            for family in ['llama','qwen']:
                status('stage_model',family=family)
                # Model bytes live in anonymous RAM descriptors, never in disk cache.
                with tempfile.TemporaryDirectory(dir=root,prefix='model-'+family+'-') as temp,ExitStack() as shared:
                    shared.fds=[];snapshot=archive.stage_base(shared,Path(temp),specs[family+'_qjl'])
                    for quant in ['kivi','qjl']:
                        cell=family+'_'+quant
                        for bits in [4,2]:
                            if cell=='llama_kivi' and bits==4:continue
                            with ExitStack() as current:
                                current.fds=[];inputs=Path(temp)/f'inputs-{quant}-{bits}';inputs.mkdir()
                                if quant=='qjl' and bits==2:
                                    for e in specs[cell]['projection_artifacts']:
                                        key=Path(e['path']).relative_to('reviewer_results').as_posix()
                                        archive.checked_input(current,inputs/'projections'/Path(e['path']).name,e,key,REPO/e['path'])
                                for profile in ['smoke','paper']:
                                    if profile=='smoke' and cell=='llama_kivi' and bits==2:
                                        reuse=json.loads((PACKAGE/'validated_smoke_import.json').read_text())
                                        assert sha(PACKAGE/'nb08f_measure.py')==reuse['worker_sha256']
                                        source=REPO/reuse['source'];assert sha(source/'validation.json')==reuse['validation_sha256']
                                        validation=json.loads((source/'validation.json').read_text());assert validation['status']=='PASS'
                                        for item in validation['files']:assert sha(source/item['name'])==item['sha256']
                                        dest=root/'smoke'/cell/f'bits{bits}';dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(source)
                                        (root/'smoke_import_receipt.json').write_text(json.dumps(reuse,indent=2))
                                        status('smoke_reused',cell=cell,bits=bits,source=str(source))
                                        continue
                                    preflight_identity=preflight();assert inventory()==binding
                                    status('running',cell=cell,bits=bits,profile=profile)
                                    dest=root/profile/cell/f'bits{bits}';dest.parent.mkdir(parents=True,exist_ok=True)
                                    command=[str(archive.PROJECT_PYTHON),'-B',str(PACKAGE/'nb08f_measure.py'),'--cell',cell,'--bits',str(bits),'--snapshot',str(snapshot),'--inputs',str(inputs),'--output',str(dest),'--profile',profile,'--selection',str(root/'selection.json')]
                                    run_command(command,root/f'{profile}-{cell}-{bits}.log',env,shared.fds+current.fds)
                                    v=json.loads((dest/'validation.json').read_text());assert v['status']=='PASS' and v['profile']==profile
                                    assert inventory()==binding
                status('model_released',family=family,model_shards='RAM descriptors closed; staged links removed')
            import nb08h_aggregate
            artifact=REPO/'artifacts/results/08h_remaining_full_grid'/root.name
            nb08h_aggregate.aggregate(root,artifact);assert inventory()==binding
            status('complete',status='PASS',package_manifest_sha256=binding,artifact=str(artifact))
            (root/'controller_terminal.json').write_text(json.dumps(dict(status='PASS',package_manifest_sha256=binding,artifact=str(artifact))))
    except BaseException as e:
        status('failed',status='FAIL',error=repr(e));(root/'controller_terminal.json').write_text(json.dumps(dict(status='FAIL',error=repr(e))))
        traceback.print_exc();raise
if __name__=='__main__':main()
