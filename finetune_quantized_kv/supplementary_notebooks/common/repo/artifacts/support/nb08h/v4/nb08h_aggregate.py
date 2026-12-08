"""Combine seven completed new cells with the immutable completed NB08e reference."""
from pathlib import Path
import json,shutil
import pandas as pd
from nb08g_report import tables,sha,CELLS

def aggregate(root,artifact):
    root=Path(root);artifact=Path(artifact);artifact.mkdir(parents=True,exist_ok=False)
    frames=[];pairs=[];evidence=[]
    for cell,bits in CELLS:
        p=root/'paper'/cell/f'bits{bits}';v=json.loads((p/'validation.json').read_text())
        assert v['status']=='PASS' and v['profile']=='paper' and v['cell']==cell and v['bits']==bits
        for f in v['files']:assert sha(p/f['name'])==f['sha256']
        raw=pd.read_csv(p/'forward_by_prompt.csv') if (p/'forward_by_prompt.csv').exists() else pd.read_csv(p/'surrogate_fidelity_by_prompt.csv')
        raw=raw[raw.evaluation_set=='heldout32']
        summary,contrasts=tables(raw,cell,bits);summary['source']='new_nb08h';frames.append(summary);pairs.append(contrasts)
        evidence.append(dict(cell=cell,bits=bits,source=str(p),validation_sha256=sha(p/'validation.json')))
        dest=artifact/'cells'/cell/f'bits{bits}';dest.mkdir(parents=True)
        for name in ['validation.json','forward_by_prompt.csv','forward_summary.csv','paired_contrasts.csv','forward_by_layer_and_bin.csv','fit_history.csv','checkpoint_selection.csv','protocol.json','prompts.json','part_manifest.json','selection.json','collection_events.csv','activation_distribution.csv']:
            if (p/name).exists():shutil.copyfile(p/name,dest/name)
    archive=root.parents[1].parent/'artifacts/results/08e_archived/surrogate_fidelity_by_prompt.csv'
    assert archive.is_file(),str(archive)
    old=pd.read_csv(archive);old=old[old.evaluation_set=='confirmatory_cross_dataset32'].copy()
    mapping={'identity':'full_kv','short300_mlp':'short_mlp','short300_lsq':'short_lsq','long32k_mlp':'long_mlp','long32k_lsq':'long_lsq'}
    old=old[old.method.isin(mapping)];old['method']=old.method.map(mapping)
    legacy,paired=tables(old,'llama_kivi',4);legacy['source']='completed_08e_reference';frames.append(legacy);pairs.append(paired)
    summary=pd.concat(frames,ignore_index=True);contrasts=pd.concat(pairs,ignore_index=True)
    assert len(summary)==40 and len(contrasts)==16
    assert set(zip(summary.cell,summary.bits))=={(c,b) for c in ['llama_kivi','llama_qjl','qwen_kivi','qwen_qjl'] for b in [2,4]}
    summary.to_csv(artifact/'forward_summary.csv',index=False);contrasts.to_csv(artifact/'paired_contrasts.csv',index=False)
    summary.to_latex(artifact/'forward_summary.tex',index=False,float_format=lambda v:f'{v:.6f}')
    contrasts.to_latex(artifact/'paired_contrasts.tex',index=False,float_format=lambda v:f'{v:.6f}')
    files=[p for p in artifact.iterdir() if p.is_file()]
    manifest=dict(status='PASS',cells=8,new_cells=7,bit_widths=[2,4],checkpoint='W0',reference='completed NB08e Llama3+KIVI 4-bit',reference_source_sha256=sha(archive),
                  new_fit_batch=64,reference_fit_batch=8,epochs=100,cohort_note='legacy reference retains its original 20-prompt cohort; seven new cells share the frozen tokenizer-common cohort',
                  comparison_scope='practical short/long calibration regimes, not a length-only causal effect',evidence=evidence,files=[dict(name=p.name,sha256=sha(p)) for p in files])
    (artifact/'validation.json').write_text(json.dumps(manifest,indent=2))
