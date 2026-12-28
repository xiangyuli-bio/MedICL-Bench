"""Run from the benchmark root. Reads predictions and manifests. Exports aggregates only."""
from pathlib import Path
import json, sys, re
from collections import defaultdict,Counter
import numpy as np
from scipy.stats import spearmanr, wilcoxon
sys.path.insert(0,str(Path.cwd()))
from medicl_bench.config import MODALITIES_ALL_10 as mods, TARGETS_43
from scripts.evaluate_media_stats import patient_level_bootstrap_ci

models='gemini-4-neon gpt-6.3-astra gemini-nano-banana-3 seggpt universeg gpt-image-2.6-sunburst qwen3.8-27b sage-s2.1-flash qwen3-vl-8b-sam2.1 medgemma-2-e4b qwen-image-edit-2511 qwen3-vl-32b qwen3-vl-8b'.split()
special=models[3:5]
targets=[t[0] for t in TARGETS_43]
def read(f):
    with open(f) as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)
def manifest(name):
    return {r['episode_id']:r for r in read('benchmark_manifests/'+name+'.jsonl')}
def records(m,runs,allowed):
    out={}
    for run in runs:
        for f in sorted((Path('predictions')/run/m).glob('predictions*.jsonl')):
            for r in read(f):
                k=r['episode_id']
                if k in allowed and (k not in out or r['api_ok']):out[k]=r
    return out
def valid(r):
    return r['api_ok'] and r['parse_status'] in ['ok','empty_mask']
def dice(r):
    return r['metrics']['dice'] if valid(r) else 0.
def means(x):return {k:float(np.mean(v)) for k,v in x.items()}
def grouped(rows,metric=dice):
    a=defaultdict(lambda:defaultdict(list))
    for r in rows:
        v=metric(r)
        if v is not None:a[r['modality'],r['target_id']][r['patient_id']].append(v)
    return {k:means(v) for k,v in a.items()}
def avg(v):return float(np.mean(list(v)))
def summarize(g):
    T={t:avg(v.values()) for (_,t),v in g.items()}
    M={m:avg(T[t] for mm,t in g if mm==m) for m in mods if any(mm==m for mm,t in g)}
    return dict(t=T,m=M,mod10=avg(M.values()),tgt43=avg(T.values()),orig9=avg(v for m,v in M.items() if m!='Pathology'))
def query(e):
    return (e['target_id'],e['query']['case_id'],e['query'].get('slice_idx'))
def split(eps):
    ss=[s for e in eps for s in e['support']]
    qq=[e['query'] for e in eps]
    def ids(key):
        a,b=({r[key] for r in v} for v in (ss,qq))
        return [len(a),len(b),len(a&b)]
    return dict(cases=ids('case_id'),keys=ids('patient_id'),n=len(qq),support_per_query=sorted(set(len(e['support']) for e in eps)))
def main():
    lean=manifest('stage2_lean_151_4shots')
    full=manifest('full_6737_4shots')
    dev=manifest('stage1_dev_88')
    assert set(lean)<=set(full) and all(query(e)==query(full[k]) for k,e in lean.items())
    d,l={query(e) for e in dev.values()},{query(e) for e in lean.values()}
    result={'dev_lean':[len(d),len(l),len(d&l)],'splits':{},'glas_classification':{},'scores':{},'full':{}}
    ep=[e for e in full.values() if e['shot']==5]
    for ds in sorted({e['dataset'] for e in ep}):
        a=[e for e in ep if e['dataset']==ds]
        z=split(a)
        z['per_target_overlap']={t:split([e for e in a if e['target_id']==t])['keys'][2] for t in sorted({e['target_id'] for e in a})}
        f=Path('canonical/manifests/'+ds+'.jsonl')
        if not f.exists():f=Path('cache/source_files')/f
        z['key_sources']=dict(Counter(r['patient_id_source'] for r in read(f)))
        result['splits'][ds]=z
    cls=manifest('task1_cls')
    for sh in (1,3):
        a=[e for e in cls.values() if e['dataset']=='glas' and e['control_mode']=='standard' and e['shot_per_class']==sh]
        result['glas_classification'][sh]=split(a)
    def tracer(suffix):
        a=[e for e in ep if e['dataset']=='psma_fdg_lesion_'+suffix]
        return [{re.sub('_(fdg|psma)$','',s['case_id']) for s in seq} for seq in ([s for e in a for s in e['support']],[e['query'] for e in a])]
    (s,q),(u,v)=tracer('psma'),tracer('fdg')
    result['tracer_cross']={'shared_support':len(s&u),'shared_query':len(q&v),'psma_support_fdg_query':len(s&v),'fdg_support_psma_query':len(u&q)}
    print(result['dev_lean'],result['glas_classification'],result['tracer_cross'])
    cache={}
    for m in models:
        rec=records(m,['stage2_balanced','stage2_core','full_6737'],full if m in special else lean)
        expected=full if m in special else lean
        assert set(rec)=={k for k,e in expected.items() if e['shot'] or m not in special}
        assert all(r['target_id']==expected[k]['target_id'] and str(r['case_id'])==str(expected[k]['query']['case_id']) for k,r in rec.items())
        a=result['scores'][m]={}
        rs={k:r for k,r in rec.items() if k in lean}
        cache[m]=rs
        for sh in ([1,3,5] if m in special else [0,1,3,5]):
            rows=[r for r in rs.values() if r['shot']==sh]
            assert len(rows)==151
            g=grouped(rows)
            z=a[sh]=summarize(g)
            assert len(z['t'])==43 and len(z['m'])==10
            z['ci']=patient_level_bootstrap_ci(g,mods)[1:]
            z['status']=dict(Counter(r['parse_status'] for r in rows))
            z['changes']=sum(dice(r)!=r['metrics']['dice'] for r in rows)
            z['n_invalid']=sum(not valid(r) for r in rows)
            z['empty_reference']=sum(r['metrics']['gt_empty'] for r in rows)
            z['legacy']=summarize(grouped(rows,lambda r:r['metrics']['dice']))['mod10']
            z['no_fdg']=summarize(grouped([r for r in rows if r['dataset']!='psma_fdg_lesion_fdg']))['mod10']
            z['positive']=summarize(grouped([r for r in rows if not r['metrics']['gt_empty']]))['mod10']
            z['assd_mod']=summarize(grouped(rows,lambda r:r['metrics']['assd_mm']))['mod10']
            D=[r for r in rows if r['metrics']['assd_mm'] is not None]
            N=[r for r in D if valid(r) and not r['metrics']['pred_empty'] and not r['metrics']['gt_empty']]
            z['distances']={k:[len(seq),avg(r['metrics']['assd_mm'] for r in seq),avg(r['metrics']['hd95_mm'] for r in seq)] for k,seq in [('all',D),('both_nonempty',N)]}
            if sh and 0 in a:
                z['delta']=[z[t]-a[0][t] for t in ['mod10','tgt43']]
                zero={query(lean[k]):dice(r) for k,r in rs.items() if not r['shot']}
                z['p']=float(wilcoxon([dice(r)-zero[query(lean[r['episode_id']])] for r in rows]).pvalue)
            if m in special:
                b=result['full'].setdefault(m,{})[sh]={}
                for condition in ('all','disjoint'):
                    seq=[r for k,r in rec.items() if r['shot']==sh and (condition=='all' or k not in lean)]
                    assert len(seq)==(6737 if condition=='all' else 6586)
                    raw=defaultdict(list)
                    for r in seq:raw[r['target_id']].append(dice(r))
                    for mode,y in [('record',summarize(grouped(seq))['t']),('query',means(raw))]:
                        x=z['t']
                        u,v=[np.array([w[t] for t in targets]) for w in (x,y)]
                        rho,p=spearmanr(u,v)
                        b[condition+'_'+mode]=dict(n=len(seq),rho=rho,p=p,mae=avg(abs(u-v)),tgt43=avg(v),t=y)
        best=max((s for s in a if s),key=lambda s:a[s]['mod10'])
        b=a[best]
        print(m,best,round(b['mod10'],3),b['ci'],[round(x,3) for x in b.get('delta',[])],round(b['assd_mod'],2),[a[s]['changes'] for s in a],flush=True)
    result['sam']={}
    poly,sam=cache['qwen3-vl-8b'],cache['qwen3-vl-8b-sam2.1']
    for sh in (0,1,3,5):
        pairs=[(poly[k],sam[k]) for k in poly if poly[k]['shot']==sh]
        a=result['sam'][sh]={}
        for kind in ['all','valid','nonempty']:
            p=[(dice(x),dice(y)) for x,y in pairs if kind=='all' or all(valid(r) and (kind=='valid' or not r['metrics']['pred_empty']) for r in (x,y))]
            x,y=np.array(p).T
            a[kind]=dict(n=len(p),polygon=avg(x),sam=avg(y),p=float(wilcoxon(y-x).pvalue))
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
