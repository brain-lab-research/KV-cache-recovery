"""Fresh W0 short/long calibration measurements; called only by the controller."""
import ast, argparse, gc, hashlib, json, math, os, random, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoTokenizer

REPO = Path(os.environ['KV_REPO'])
SUPPORT = REPO/'artifacts/support'
sys.path.insert(0, str(SUPPORT))
parser=argparse.ArgumentParser()
parser.add_argument('--cell', required=True); parser.add_argument('--bits',type=int,required=True)
parser.add_argument('--snapshot',type=Path,required=True); parser.add_argument('--inputs',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True); parser.add_argument('--profile',choices=['smoke','paper'],required=True)
parser.add_argument('--selection',type=Path,required=True)
A=parser.parse_args()
saved_argv=sys.argv
sys.argv=['nb01_measure_forward.py',A.cell,str(A.bits),str(A.snapshot),str(A.inputs),str(A.output)]
import nb01_measure_forward as base
from nb08f_training_lsq import AttnOutputApproxLSQ as TrainingLSQ
sys.argv=saved_argv
SEED=20261025
OUT=A.output; OUT.mkdir(parents=True,exist_ok=False)
ART=REPO/'artifacts'
LAYERS=base.LAYERS

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,value):
    p=OUT/name; t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,allow_nan=False)); t.replace(p)
def stage(stage,**kwargs):
    write('stage.json',dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**kwargs))
    print(stage,kwargs,flush=True)
def preserve_checkpoint(p,fd):
    # Only newly fitted result checkpoints are archived; model-download caches are never uploaded.
    subprocess.run(['/usr/bin/python','-B',str(Path(__file__).with_name('nb08f_archive.py')),'--file',str(p),'--fd',str(fd)],check=True,stdout=subprocess.DEVNULL,pass_fds=(fd,))
    assert not p.exists()
    return json.loads(p.with_name(p.name+'.archive.json').read_text())

tokenizer=AutoTokenizer.from_pretrained(str(A.snapshot),local_files_only=True)
split=json.loads((ART/'results/08e_archived/surrogate_split_manifest.json').read_text())
confirm=json.loads((ART/'results/08e_archived/confirmatory_set_manifest.json').read_text())['entries']
cache=REPO.parent/'datasets'; datasets={}; dataset_records={}
def dataset(task):
    if task not in datasets:
        if task=='gsm8k':p=cache/'gsm8k/main/0.0.0/cc7b047b6e5bb11b4f1af84efc572db110a51b3c/gsm8k-train.arrow'
        else:p=cache/f'THUDM___long_bench/{task}/1.0.0/4a916a4bde5c3481ac49b84d5dde69a9d2eefcd67f884ef65b3d97ee7cc91f3e/long_bench-test.arrow'
        datasets[task]=Dataset.from_file(str(p)); dataset_records[task]=dict(path=str(p),sha256=sha(p))
    return datasets[task]
def example(sid,role,task,index,length):
    item=dataset(task)[index]
    if task=='gsm8k':
        text="You are a helpful math tutor. Solve the problem step by step and give the final numeric answer in format '####Answer:'.\n\nProblem: {question}\n".format(question=item['question'].strip())
        ids=tokenizer(text,return_tensors='pt',add_special_tokens=True).input_ids
    else:
        text=f"Context:\n{item['context']}\n\nQuestion:\n{item['input']}\n\nAnswer concisely from the context."
        ids=tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True,return_tensors='pt')
        if ids.shape[1]<length:raise ValueError(f'Insufficient exact context: {sid}: {ids.shape[1]} < {length}')
        ids=ids[:,-length:].contiguous()
    return dict(sequence_id=sid,role=role,task=task,index=index,prompt_ids=ids,
                prompt_sha256=base.tensor_sha(ids),content_sha256=hashlib.sha256(tokenizer.decode(ids[0],skip_special_tokens=False).encode()).hexdigest(),
                prompt_tokens=ids.shape[1],decode_steps=300 if task=='gsm8k' else 64)

stage('prepare_prompts')
selection=json.loads(A.selection.read_text());examples=[]
body={k:v for k,v in selection.items() if k!='manifest_sha256'}
assert hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()==selection['manifest_sha256']
for role in ['short_train','short_val','long_train','long_val','heldout32','exploratory65']:
    records=[e for e in selection['records'] if e['role']==role]
    if A.profile=='smoke':records=records[:1]
    for e in records:
        value=example(e['sequence_id'],role,e['task'],e['index'],e['length'])
        assert value['prompt_sha256']==e['token_sha256'][base.FAMILY]
        examples.append(value)
write('selection.json',selection)
if A.profile=='smoke':
    for e in examples:e['decode_steps']=8
groups={role:[e for e in examples if e['role']==role] for role in ['short_train','short_val','long_train','long_val','heldout32','exploratory65']}
for key in ['prompt_sha256','content_sha256']:
    seen=set()
    for role,items in groups.items():
        values=[e[key] for e in items]
        assert len(set(values))==len(values),(role,key,'duplicates')
        assert not seen.intersection(values),(role,key,'overlap')
        seen.update(values)
meta=[{k:v for k,v in e.items() if k!='prompt_ids'} for e in examples]
write('prompts.json',meta); write('datasets.json',dataset_records)
torch.save({e['sequence_id']:e['prompt_ids'] for e in examples},OUT/'prompt_tokens.pt')
write('protocol.json',dict(cell=A.cell,bits=A.bits,profile=A.profile,checkpoint='W0',layers=list(LAYERS),
      epochs=2 if A.profile=='smoke' else 100,batch_size=64,learning_rate=1e-4,seed=SEED,
      primary='heldout32',selection='earliest minimum prompt-disjoint validation elementwise MSE',
      fit_optimizer='AdamW fused=True; FP32, TF32 disabled',
      lsq_training='published training class with scale-gradient normalization; log(expm1(scale)) inverse-softplus initialization',
      trajectory='native greedy continuation, fixed across surrogate evaluations within a cell',
      length_only_control=False,gradient_probe_in_this_notebook=False))
stage('load_model')
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
model=base.load_attention_model(); model.requires_grad_(False)

@torch.inference_mode()
def collect(e):
    hook_rows={l:[] for l in LAYERS}; handles=[]
    for l in LAYERS:
        att=model.model.layers[l].self_attn
        att.log_data=True;att.original_attn_embs=[];att.quantized_attn_embs=[]
        def hook(module,args,l=l):
            if args[0].shape[1]==1:hook_rows[l].append(args[0][0].detach().cpu().half())
        handles.append(att.o_proj.register_forward_pre_hook(hook))
    out=past=None; continuation=[]; started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        out=model(input_ids=e['prompt_ids'].cuda(),use_cache=True,return_dict=True)
        past=out.past_key_values;token=out.logits[:,-1:].argmax(-1);del out
        for step in range(e['decode_steps']):
            continuation.append(token.cpu())
            out=model(input_ids=token,past_key_values=past,use_cache=True,return_dict=True)
            past=out.past_key_values;token=out.logits[:,-1:].argmax(-1);del out
        pairs={};checks=[]
        for l in LAYERS:
            att=model.model.layers[l].self_attn
            x=torch.cat(att.original_attn_embs,dim=1)[0,-e['decode_steps']:].float().cpu()
            y=torch.cat(att.quantized_attn_embs,dim=1)[0,-e['decode_steps']:].float().cpu()
            hooked=torch.cat(hook_rows[l]).float()
            assert x.shape==y.shape==hooked.shape==(e['decode_steps'],4096)
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            nmse=float((hooked-y).square().sum()/y.square().sum())
            qerr=float((x-y).double().square().sum()/y.double().square().sum())
            assert math.isfinite(nmse) and nmse<=2e-5 and math.isfinite(qerr) and qerr>1e-12,(l,nmse,qerr)
            checks.append(dict(layer=l,hook_nmse=nmse,quantization_nmse=qerr))
            pairs[l]=dict(z_fp=x.half(),z_quant=y.half())
        return dict(sequence_id=e['sequence_id'],prompt_sha256=e['prompt_sha256'],pairs=pairs,checks=checks,
                    continuation_ids=torch.cat(continuation,dim=1),seconds=time.perf_counter()-started,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    finally:
        for h in handles:h.remove()
        for l in LAYERS:
            att=model.model.layers[l].self_attn;att.log_data=False;att.original_attn_embs=[];att.quantized_attn_embs=[]
        del past

reuse_contract=json.loads((Path(__file__).with_name('verified_native_imports.json')).read_text())
reuse_by_id={}
if A.profile=='paper' and A.cell==reuse_contract['cell'] and A.bits==reuse_contract['bits']:
    assert sha(A.selection)==reuse_contract['selection_sha256']
    current_source=Path(__file__).read_text()
    current_node=next(n for n in ast.parse(current_source).body if isinstance(n,ast.FunctionDef) and n.name=='collect')
    assert hashlib.sha256(ast.dump(current_node,include_attributes=False).encode()).hexdigest()==reuse_contract['collector_ast_sha256']
    reuse_by_id={item['sequence_id']:item for item in reuse_contract['parts']}
imported_native_parts=[]
pairs_dir=OUT/'activation_parts';pairs_dir.mkdir()
events=[];part_records=[]
# Long-context feasibility is checked first, before spending time on short collection.
ordered=sorted(examples,key=lambda e:({'heldout32':0,'exploratory65':1,'short_train':2,'short_val':3,'long_train':4,'long_val':5}[e['role']],e['sequence_id']))
for i,e in enumerate(ordered):
    if shutil.disk_usage(REPO).free<25*2**30+64*2**20:raise RuntimeError('25 GiB disk reserve before activation part')
    imported=reuse_by_id.get(e['sequence_id'])
    if imported:
        source=REPO/imported['path']
        if source.is_file():
            assert imported['prompt_sha256']==e['prompt_sha256'] and imported['decode_steps']==e['decode_steps']
            assert sha(source)==imported['sha256']
            stage('import_verified_native_part',completed=i,total=len(examples),role=e['role'],sequence_id=e['sequence_id'])
            dest=pairs_dir/(e['sequence_id']+'.pt');dest.symlink_to(source.resolve())
            payload=torch.load(source,map_location='cpu',weights_only=False)
            records_entry=dict(name=dest.name,sha256=imported['sha256'],prompt_sha256=e['prompt_sha256'],source_path=imported['path'],source_type='independently_verified_native_part')
            part_records.append(records_entry);imported_native_parts.append(records_entry)
            events.append(dict(sequence_id=e['sequence_id'],role=e['role'],seconds=payload['seconds'],peak_allocated_gib=payload['peak_allocated_gib'],new_gpu_seconds=0.0,collection_source='verified_import'))
            pd.DataFrame(events).to_csv(OUT/'collection_events.csv',index=False)
            del payload
            continue
    stage('collect',completed=i,total=len(examples),role=e['role'],sequence_id=e['sequence_id'])
    payload=collect(e);p=pairs_dir/(e['sequence_id']+'.pt');t=p.with_suffix('.tmp')
    torch.save(payload,t);t.replace(p)
    part_records.append(dict(name=p.name,sha256=sha(p),prompt_sha256=e['prompt_sha256']))
    events.append(dict(sequence_id=e['sequence_id'],role=e['role'],seconds=payload['seconds'],peak_allocated_gib=payload['peak_allocated_gib'],new_gpu_seconds=payload['seconds'],collection_source='fresh'))
    pd.DataFrame(events).to_csv(OUT/'collection_events.csv',index=False)
    del payload;gc.collect();torch.cuda.empty_cache()
write('part_manifest.json',part_records)
write('native_import_receipt.json',dict(source_root=reuse_contract['source_root'],collector_ast_sha256=reuse_contract['collector_ast_sha256'],imported_count=len(imported_native_parts),parts=imported_native_parts))
del model;gc.collect();torch.cuda.empty_cache()

def load(e,l):
    p=pairs_dir/(e['sequence_id']+'.pt')
    payload=torch.load(p,map_location='cpu',weights_only=False)
    assert payload['prompt_sha256']==e['prompt_sha256']
    return payload['pairs'][l]['z_fp'].float(),payload['pairs'][l]['z_quant'].float()
def xy(role,l):
    values=[load(e,l) for e in groups[role]]
    return torch.cat([x for x,y in values]).cuda(),torch.cat([y for x,y in values]).cuda()
def instantiate(kind):
    if kind=='lsq':m=TrainingLSQ().cuda().float()
    else:
        m=(base.LlamaMLP if A.cell.startswith('llama') else base.QwenMLP)().cuda().float()
        if A.cell.startswith('llama'):m.net.append(torch.nn.GELU()) # Published NB08e architecture.
    return m
@torch.no_grad()
def mse(m,x,y):
    m.eval();s=0.
    for i in range(0,len(x),128):s+=float((m(x[i:i+128])-y[i:i+128]).double().square().sum())
    return s/y.numel()
@torch.no_grad()
def predicted(m,x):
    return torch.cat([m(x[i:i+128].cuda()).float().cpu() for i in range(0,len(x),128)])
def stats(p,y):
    p=p.double();y=y.double()
    return dict(sse=float((p-y).square().sum()),target_energy=float(y.square().sum()),dot=float((p*y).sum()),pred_energy=float(p.square().sum()),n_elements=p.numel())
metric_rows=[];activation_rows=[];history=[];selections=[]
bins=[(0,8,'1-8'),(8,32,'9-32'),(32,64,'33-64'),(64,300,'65-300')]
for l in LAYERS:
    for role in ['short_val','long_val','heldout32','exploratory65']:
        for e in groups[role]:
            x,y=load(e,l)
            activation_rows.append(dict(sequence_id=e['sequence_id'],role=role,layer=l,mean=float(x.mean()),std=float(x.std()),rms=float(x.square().mean().sqrt()),mean_l2=float(x.norm(dim=-1).mean())))
            for lo,hi,label in bins:
                if lo<len(x):metric_rows.append(dict(sequence_id=e['sequence_id'],evaluation_set=role,layer=l,method='full_kv',decode_bin=label,**stats(x[lo:hi],y[lo:hi])))
for calibration in ['short','long']:
    for l in LAYERS:
        x,y=xy(calibration+'_train',l);xv,yv=xy(calibration+'_val',l)
        for ki,kind in enumerate(['mlp','lsq']):
            seed=SEED+l+ki*1000+(10000 if calibration=='long' else 0)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            m=instantiate(kind)
            if kind=='lsq':m(x[:64])
            opt=torch.optim.AdamW(m.parameters(),lr=1e-4,fused=True)
            best=math.inf;selected=None;selected_epoch=None
            for epoch in range(1,(2 if A.profile=='smoke' else 100)+1):
                stage('fit',calibration=calibration,layer=l,method=kind,epoch=epoch)
                m.train();order=torch.randperm(len(x),device='cuda');train_sse=0.
                for start in range(0,len(x),64):
                    idx=order[start:start+64];opt.zero_grad(set_to_none=True)
                    loss=F.mse_loss(m(x[idx]),y[idx]);assert torch.isfinite(loss)
                    loss.backward()
                    opt.step();train_sse+=float(loss.detach())*len(idx)
                val=mse(m,xv,yv);assert math.isfinite(val)
                history.append(dict(calibration=calibration,layer=l,method=kind,epoch=epoch,train_mse=train_sse/len(x),validation_mse=val))
                if val<best:
                    best=val;selected_epoch=epoch;selected={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                pd.DataFrame(history).to_csv(OUT/'fit_history.csv',index=False)
            del opt;m.load_state_dict(selected);m.eval().requires_grad_(False)
            p=OUT/f'{calibration}_{kind}_layer{l}.pt'
            if shutil.disk_usage(REPO).free<25*2**30+8*2**20:raise RuntimeError('25 GiB disk reserve before checkpoint metadata')
            fd=os.memfd_create('nb08h-checkpoint-'+p.name)
            with os.fdopen(fd,'w+b') as checkpoint_stream:
                torch.save(dict(state_dict=selected,selected_epoch=selected_epoch,validation_mse=best,seed=seed,cell=A.cell,bits=A.bits,calibration=calibration,layer=l),checkpoint_stream)
                checkpoint_stream.flush();checkpoint_stream.seek(0)
                checkpoint=preserve_checkpoint(p,checkpoint_stream.fileno())
            selections.append(dict(calibration=calibration,layer=l,method=kind,selected_epoch=selected_epoch,validation_mse=best,**checkpoint))
            pd.DataFrame(selections).to_csv(OUT/'checkpoint_selection.csv',index=False)
            for role in ['short_val','long_val','heldout32','exploratory65']:
                for e in groups[role]:
                    xx,yy=load(e,l);pred=predicted(m,xx)
                    assert torch.isfinite(pred).all()
                    for lo,hi,label in bins:
                        if lo<len(xx):metric_rows.append(dict(sequence_id=e['sequence_id'],evaluation_set=role,layer=l,method=calibration+'_'+kind,decode_bin=label,**stats(pred[lo:hi],yy[lo:hi])))
            del m,selected;gc.collect();torch.cuda.empty_cache()
        del x,y,xv,yv;gc.collect();torch.cuda.empty_cache()
pd.DataFrame(metric_rows).to_csv(OUT/'forward_by_prompt.csv',index=False)
pd.DataFrame(activation_rows).to_csv(OUT/'activation_distribution.csv',index=False)
import nb08f_report
nb08f_report.cell_tables(OUT,A.cell,A.bits,A.profile)
stage('complete',status='PASS')
