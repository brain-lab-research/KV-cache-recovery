"""CPU-only aggregation and prompt-cluster bootstrap for the fresh NB08f grid."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def cell_tables(path,cell,bits,profile):
    path=Path(path);df=pd.read_csv(path/'forward_by_prompt.csv')
    cols=['sse','target_energy','dot','pred_energy','n_elements']
    assert np.isfinite(df[cols]).all().all() and (df.target_energy>0).all()
    rows=[]
    for (ev,method),f in df.groupby(['evaluation_set','method']):
        p=f.groupby('sequence_id')[cols].sum().sort_index();v=p.to_numpy();n=len(v)
        indices=np.random.default_rng(20261025).integers(n,size=(10000,n))
        boot=v[indices].sum(1);total=v.sum(0)
        nmse=total[0]/total[1];cos=total[2]/np.sqrt(total[1]*total[3])
        nlo,nhi=np.quantile(boot[:,0]/boot[:,1],[.025,.975]);clo,chi=np.quantile(boot[:,2]/np.sqrt(boot[:,1]*boot[:,3]),[.025,.975])
        rows.append(dict(cell=cell,bits=bits,evaluation_set=ev,method=method,nmse=nmse,nmse_ci_low=nlo if n>1 else None,nmse_ci_high=nhi if n>1 else None,cosine=cos,cosine_ci_low=clo if n>1 else None,cosine_ci_high=chi if n>1 else None,n_prompts=n))
    pd.DataFrame(rows).to_csv(path/'forward_summary.csv',index=False)
    contrasts=[]
    for ev,f in df.groupby('evaluation_set'):
        for kind in ['mlp','lsq']:
            a=f[f.method=='short_'+kind].groupby('sequence_id')[cols].sum().sort_index()
            b=f[f.method=='long_'+kind].groupby('sequence_id')[cols].sum().sort_index()
            assert a.index.equals(b.index) and np.array_equal(a.target_energy,b.target_energy)
            numerator=(a.sse-b.sse).to_numpy();energy=a.target_energy.to_numpy();n=len(a)
            indices=np.random.default_rng(20261025).integers(n,size=(10000,n))
            lo,hi=np.quantile(numerator[indices].sum(1)/energy[indices].sum(1),[.025,.975])
            contrasts.append(dict(cell=cell,bits=bits,evaluation_set=ev,method=kind,contrast='short_minus_long_nmse',estimate=numerator.sum()/energy.sum(),ci_low=lo if n>1 else None,ci_high=hi if n>1 else None,n_prompts=n))
    pd.DataFrame(contrasts).to_csv(path/'paired_contrasts.csv',index=False)
    keys=['evaluation_set','layer','method','decode_bin']
    bybin=df.groupby(keys)[cols].sum().reset_index();bybin['nmse']=bybin.sse/bybin.target_energy;bybin['cosine']=bybin['dot']/np.sqrt(bybin.target_energy*bybin.pred_energy)
    bybin.to_csv(path/'forward_by_layer_and_bin.csv',index=False)
    protocol=json.loads((path/'protocol.json').read_text());prompts=json.loads((path/'prompts.json').read_text())
    expected=json.loads((path/'selection.json').read_text())['roles'] if profile=='paper' else {k:1 for k in ['short_train','short_val','long_train','long_val','heldout32','exploratory65']}
    assert {k:sum(e['role']==k for e in prompts) for k in expected}==expected
    parts=json.loads((path/'part_manifest.json').read_text())
    assert len(parts)==sum(expected.values())
    assert {e['name'] for e in parts}=={p.name for p in (path/'activation_parts').glob('*.pt')}
    for e in parts:assert digest(path/'activation_parts'/e['name'])==e['sha256']
    expected_rows=sum(expected[k]*(4 if k=='short_val' and profile=='paper' else 3 if profile=='paper' else 1)*4*5 for k in ['short_val','long_val','heldout32','exploratory65'])
    assert len(df)==expected_rows and not df.duplicated(['sequence_id','evaluation_set','layer','method','decode_bin']).any()
    selection=pd.read_csv(path/'checkpoint_selection.csv');history=pd.read_csv(path/'fit_history.csv')
    assert len(selection)==16 and len(history)==16*protocol['epochs']
    for _,s in selection.iterrows():
        h=history[(history.calibration==s.calibration)&(history.layer==s.layer)&(history.method==s.method)].sort_values('epoch')
        best=h.loc[h.validation_mse.idxmin()];assert int(best.epoch)==int(s.selected_epoch)
        assert bool(s.readback_verified)
    files=[p for p in path.glob('*') if p.is_file() and p.name not in ['validation.json','stage.json']]
    report=dict(status='PASS',profile=profile,cell=cell,bits=bits,model_forward_reexecuted=True,checkpoint='W0',gradient_probe=False,
                n_prompt_parts=sum(expected.values()),n_metric_rows=len(df),n_fits=16,
                files=[dict(name=p.name,sha256=digest(p)) for p in sorted(files)])
    (path/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

def grid_tables(root):
    root=Path(root);tables=[];paired=[]
    for family in ['llama','qwen']:
        for quant in ['kivi','qjl']:
            for bits in [4,2]:
                p=root/f'{family}_{quant}'/f'bits{bits}'
                v=json.loads((p/'validation.json').read_text());assert v['status']=='PASS' and v['profile']=='paper'
                for e in v['files']:assert digest(p/e['name'])==e['sha256']
                tables.append(pd.read_csv(p/'forward_summary.csv'));paired.append(pd.read_csv(p/'paired_contrasts.csv'))
    pd.concat(tables).to_csv(root/'forward_summary.csv',index=False)
    pd.concat(paired).to_csv(root/'paired_contrasts.csv',index=False)
    files=['forward_summary.csv','paired_contrasts.csv']
    (root/'validation.json').write_text(json.dumps(dict(status='PASS',cells=4,bit_widths=[2,4],checkpoint='W0',files=[dict(name=f,sha256=digest(root/f)) for f in files]),indent=2))
