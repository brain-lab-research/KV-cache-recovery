"""Freeze shared source documents and exact token hashes for both model tokenizers."""
import argparse,hashlib,json,os,sys
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer
import torch

p=argparse.ArgumentParser();p.add_argument('--llama',type=Path,required=True);p.add_argument('--qwen',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=Path(os.environ['KV_REPO']);cache=r.parent/'datasets';art=r/'artifacts'
tokenizers={f:AutoTokenizer.from_pretrained(str(getattr(a,f)),local_files_only=True) for f in ['llama','qwen']}
from transformers.utils import logging
logging.set_verbosity_error()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tsha(t):
    header=json.dumps({'shape':list(t.shape),'dtype':str(t.dtype)},sort_keys=True).encode();h=hashlib.sha256(header);h.update(t.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes());return h.hexdigest()
datasets={};fingerprints={}
def data(task):
    if task not in datasets:
        path=cache/'gsm8k/main/0.0.0/cc7b047b6e5bb11b4f1af84efc572db110a51b3c/gsm8k-train.arrow' if task=='gsm8k' else cache/f'THUDM___long_bench/{task}/1.0.0/4a916a4bde5c3481ac49b84d5dde69a9d2eefcd67f884ef65b3d97ee7cc91f3e/long_bench-test.arrow'
        datasets[task]=Dataset.from_file(str(path));fingerprints[task]=dict(path=str(path),sha256=sha(path))
    return datasets[task]
def text(item,short=False):
    if short:return "You are a helpful math tutor. Solve the problem step by step and give the final numeric answer in format '####Answer:'.\n\nProblem: {question}\n".format(question=item['question'].strip())
    return f"Context:\n{item['context']}\n\nQuestion:\n{item['input']}\n\nAnswer concisely from the context."
def tokens(t,short=False):
    return {f:(tok(t,return_tensors='pt',add_special_tokens=True).input_ids if short else tok.apply_chat_template([dict(role='user',content=t)],tokenize=True,add_generation_prompt=True,return_tensors='pt')) for f,tok in tokenizers.items()}
seen_source=set();seen_tokens={f:set() for f in tokenizers};records=[]
def add(task,index,role,ids,length=None):
    content=hashlib.sha256(text(data(task)[index],task=='gsm8k').encode()).hexdigest()
    cropped={f:(v[:,-length:].contiguous() if length else v) for f,v in ids.items()}
    hashes={f:tsha(v) for f,v in cropped.items()}
    if content in seen_source or any(hashes[f] in seen_tokens[f] for f in hashes):return False
    seen_source.add(content)
    for f,h in hashes.items():seen_tokens[f].add(h)
    records.append(dict(sequence_id=f'{task}-{index}-{role}',task=task,index=index,role=role,length=length,source_sha256=content,token_sha256=hashes,token_counts={f:v.shape[1] for f,v in cropped.items()}))
    return True
old=json.loads((art/'results/08e_archived/surrogate_split_manifest.json').read_text())
for role in ['short_train','short_val']:
    for sid in old[role]:
        index=int(sid.split('-')[-1]);assert add('gsm8k',index,role,tokens(text(data('gsm8k')[index],True),True))
print('Short prompts frozen',flush=True)
eligible=[];extreme=[]
for i,item in enumerate(data('narrativeqa')):
    t=text(item)
    if len(t)<60000:continue
    ids=tokens(t);minimum=min(v.shape[1] for v in ids.values())
    if minimum>=32768:eligible.append((i,ids,minimum))
    if minimum>=65000:extreme.append((i,ids,minimum))
extreme.sort(key=lambda e:(-e[2],e[0]));reserved={i for i,_,_ in extreme[:9]}
long_count=0
for i,ids,_ in eligible:
    if i in reserved:continue
    role='long_train' if long_count<42 else 'long_val'
    if add('narrativeqa',i,role,ids,32768):long_count+=1
    if long_count==47:break
assert long_count==47,('insufficient shared long documents',long_count)
extreme_count=0
for i,ids,_ in extreme:
    if add('narrativeqa',i,'exploratory65',ids,65000):extreme_count+=1
    if extreme_count==9:break
assert extreme_count>0,'No common 65k document'
print('NarrativeQA frozen: 47 calibration and',extreme_count,'65k prompts',flush=True)
tasks=['lcc','lcc_e','repobench-p','repobench-p_e','lsht']
candidates={}
for task in tasks:
    candidates[task]=[]
    for i,item in enumerate(data(task)):
        t=text(item)
        if len(t)<60000:continue
        ids=tokens(t)
        if min(v.shape[1] for v in ids.values())>=32768:candidates[task].append((i,ids))
        if len(candidates[task])>=30:break
    print('Eligible primary candidates',task,len(candidates[task]),flush=True)
count=0
for rank in range(30):
    for task in tasks:
        if rank<len(candidates[task]):
            i,ids=candidates[task][rank]
            if add(task,i,'heldout32',ids,32768):count+=1
            if count==20:break
    if count==20:break
assert count==20,('insufficient primary documents',count)
obj=dict(version=1,selection='fixed source-index scan, tokenizer-common length eligibility, exact raw and token hash deduplication; frozen before fitting',
         seed=20261025,records=records,datasets=fingerprints,roles={role:sum(v['role']==role for v in records) for role in sorted({v['role'] for v in records})},
         source_protocol='08e with common-tokenizer document reselection; fresh results, no reuse of historical activations',
         causal_length_only=False,primary_tasks=tasks)
obj['manifest_sha256']=hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
a.output.write_text(json.dumps(obj,indent=2));print('FROZEN',obj['roles'],obj['manifest_sha256'],flush=True)
