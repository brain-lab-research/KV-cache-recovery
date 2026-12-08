import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

CELLS=[('llama_kivi',2),('llama_qjl',4),('llama_qjl',2),('qwen_kivi',4),('qwen_kivi',2),('qwen_qjl',4),('qwen_qjl',2)]
COLS=['sse','target_energy','dot','pred_energy','n_elements']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tables(df,cell,bits):
    assert np.isfinite(df[COLS]).all().all() and (df.target_energy>0).all()
    out=[]
    for method,f in df.groupby('method'):
        v=f.groupby('sequence_id')[COLS].sum().sort_index().to_numpy();n=len(v);assert n==20
        boot=v[np.random.default_rng(20261025).integers(n,size=(10000,n))].sum(1);total=v.sum(0)
        nci=np.quantile(boot[:,0]/boot[:,1],[.025,.975]);cci=np.quantile(boot[:,2]/np.sqrt(boot[:,1]*boot[:,3]),[.025,.975])
        out.append(dict(cell=cell,bits=bits,method=method,nmse=total[0]/total[1],nmse_ci_low=nci[0],nmse_ci_high=nci[1],cosine=total[2]/np.sqrt(total[1]*total[3]),cosine_ci_low=cci[0],cosine_ci_high=cci[1],n_prompts=n))
    paired=[]
    if any(df.method.str.startswith('long_')):
        for kind in ['mlp','lsq']:
            a=df[df.method=='short_'+kind].groupby('sequence_id')[COLS].sum().sort_index();b=df[df.method=='long_'+kind].groupby('sequence_id')[COLS].sum().sort_index()
            assert a.index.equals(b.index) and np.allclose(a.target_energy,b.target_energy,rtol=1e-14)
            num=(a.sse-b.sse).to_numpy();den=a.target_energy.to_numpy();indices=np.random.default_rng(20261025).integers(len(a),size=(10000,len(a)));lo,hi=np.quantile(num[indices].sum(1)/den[indices].sum(1),[.025,.975])
            paired.append(dict(cell=cell,bits=bits,method=kind,contrast='short_minus_long_nmse',estimate=num.sum()/den.sum(),ci_low=lo,ci_high=hi,n_prompts=len(a)))
    return pd.DataFrame(out),pd.DataFrame(paired)
def cell(root,cell,bits,phase):
    root=Path(root);df=pd.read_csv(root/'forward_by_prompt.csv');methods={'full_kv','short_mlp','short_lsq'}|({'long_mlp','long_lsq'} if phase=='long' else set())
    assert set(df.method)==methods and len(df)==20*4*3*len(methods)
    assert not df.duplicated(['sequence_id','layer','method','decode_bin']).any()
    parts=json.loads((root/'part_manifest.json').read_text());assert len(parts)==(20 if phase=='primary' else 47)
    for item in parts:assert sha(root/'activation_parts'/item['name'])==item['sha256']
    if phase=='long':
        h=pd.read_csv(root/'fit_history.csv');s=pd.read_csv(root/'checkpoint_selection.csv');assert len(h)==800 and len(s)==8
        for _,v in s.iterrows():
            sub=h[(h.layer==v.layer)&(h.method==v.method)].sort_values('epoch');assert int(sub.loc[sub.validation_mse.idxmin()].epoch)==int(v.selected_epoch) and bool(v.readback_verified)
    forward,paired=tables(df,cell,bits);forward.to_csv(root/'forward_summary.csv',index=False)
    if len(paired):paired.to_csv(root/'paired_contrasts.csv',index=False)
    files=[p for p in root.iterdir() if p.is_file() and p.name not in ['stage.json','validation.json']]
    (root/'validation.json').write_text(json.dumps(dict(status='PASS',cell=cell,bits=bits,phase=phase,n_prompts=20,n_metric_rows=len(df),files=[dict(name=p.name,sha256=sha(p)) for p in sorted(files)]),indent=2))
def aggregate(run,phase,artifact):
    run=Path(run);artifact=Path(artifact);frames=[];contrasts=[]
    for name,bits in CELLS:
        p=run/phase/name/f'bits{bits}';v=json.loads((p/'validation.json').read_text());assert v['status']=='PASS'
        for item in v['files']:assert sha(p/item['name'])==item['sha256']
        f=pd.read_csv(p/'forward_summary.csv');f['source']='fresh_missing_cell';frames.append(f)
        if phase=='long':contrasts.append(pd.read_csv(p/'paired_contrasts.csv'))
    # Reuse the completed 08e reference cell; never run it again.
    archived=artifact.parent/'08e_archived/surrogate_fidelity_by_prompt.csv';old=pd.read_csv(archived);old=old[old.evaluation_set=='confirmatory_cross_dataset32'].copy()
    mapping={'identity':'full_kv','short300_mlp':'short_mlp','short300_lsq':'short_lsq','long32k_mlp':'long_mlp','long32k_lsq':'long_lsq'}
    old=old[old.method.isin(mapping)];old['method']=old.method.map(mapping)
    if phase=='primary':old=old[~old.method.str.startswith('long_')]
    legacy,paired=tables(old,'llama_kivi',4);legacy['source']='completed_08e_reference';frames.append(legacy)
    if phase=='long':contrasts.append(paired)
    target=artifact/phase;target.mkdir(parents=True,exist_ok=False)
    summary=pd.concat(frames,ignore_index=True);assert len(summary)==8*(3 if phase=='primary' else 5)
    summary.to_csv(target/'forward_summary.csv',index=False)
    if contrasts:pd.concat(contrasts,ignore_index=True).to_csv(target/'paired_contrasts.csv',index=False)
    summary.to_latex(target/'forward_summary.tex',index=False,float_format=lambda v:f'{v:.6f}')
    files=[p for p in target.iterdir() if p.is_file()]
    (target/'validation.json').write_text(json.dumps(dict(status='PASS',phase=phase,configurations=4,cells=8,new_cells=7,reference='completed 08e Llama3+KIVI 4-bit',reference_sha256=sha(archived),new_cells_long_fit_batch=256,reference_long_fit_batch=8,comparison_scope='practical calibration regimes; not length-only causal control',files=[dict(name=p.name,sha256=sha(p)) for p in files]),indent=2))
