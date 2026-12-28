"""Offline checks for revised tables and figures. Run with Python 3.9+, NumPy and SciPy."""
from pathlib import Path
import json,sys
import numpy as np
from scipy import stats
from statistics import mean,stdev
base=Path(__file__).resolve().parent
def read(f):
    return json.loads((base/(f+'.json')).read_text())
def save(f,d):
    (base/(f+'.json')).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
D=read('audit_archive')
A=D['scores']
B=read('audit_probes')
V=read('export_vectors')
G=read('audit_geometry')
P=read('plotdata')
S=read('supplement')
M=read('mask_results')
R=read('reanalysis')['raw']
names=['Gemini 4 Neon','GPT-6.3 Astra','Nano Banana 3','SegGPT','UniverSeg','GPT-Image-2.6','Qwen3.8-27B*','Sage-S2.1-Flash*','Qwen3-VL-8B+SAM2.1','MedGemma 2 E4B','Qwen-Image-Edit','Qwen3-VL-32B','Qwen3-VL-8B']
ids=dict(zip(names,['gemini-4-neon', 'gpt-6.3-astra', 'gemini-nano-banana-3', 'seggpt', 'universeg', 'gpt-image-2.6-sunburst', 'qwen3.8-27b', 'sage-s2.1-flash', 'qwen3-vl-8b-sam2.1', 'medgemma-2-e4b', 'qwen-image-edit-2511', 'qwen3-vl-32b', 'qwen3-vl-8b']))
assert set(ids.values())==set(A)
tids=[t[0] for t in P['info']]
tm={t:m for t,m,ds in P['info']}
mods=list(dict.fromkeys(tm.values()))
refresh='--refresh' in sys.argv
ci={}
def bootstrap(records):
    # Preserve the original order within modality, target and record.
    groups=[[np.array(v) for t,v in records.items() if tm[t]==m] for m in mods]
    rng=np.random.default_rng(42)
    samples=[]
    for i in range(1000):
        samples.append(np.mean([np.mean([v[rng.integers(0,len(v),len(v))].mean() for v in g]) for g in groups]))
    return np.percentile(samples,[2.5,97.5])
for name,m in ids.items():
    sr=S['scores'][m]
    for k,z in A[m].items():
        r=V[m][k]['record']
        assert len(V[m][k]['query'])==151 and len(r)==43
        assert all(np.isclose(mean(r[t]),z['t'][t]) for t in tids)
        assert np.isclose(mean(z['m'].values()),z['mod10'])
        assert np.isclose(mean(z['t'].values()),z['tgt43'])
        if k!='0' and '0' in A[m]:
            p=stats.wilcoxon(V[m][k]['query'],V[m]['0']['query']).pvalue
            assert abs(z['p']-p)<1.e-8,(m,k,p,z['p'])
        if '--bootstrap' in sys.argv:
            c=bootstrap(r)
            assert np.max(abs(c-z['ci']))<.0051,(m,k,c,z['ci'])
        shot=sr['shots'][k]
        if refresh:
            shot.update(tgt=z['t'],mod=z['m'],mod10=z['mod10'],tgt43=z['tgt43'],se={t:stdev(v)/len(v)**.5 if len(v)>1 else None for t,v in r.items()})
            P['scores'][m]['mask'].setdefault(k,{}).update(mod=z['m'],mod10=z['mod10'])
        assert np.isclose(shot['mod10'],z['mod10'])
        assert all(np.isclose(shot['tgt'][t],z['t'][t]) for t in tids)
        assert np.isclose(P['scores'][m]['mask'][k]['mod10'],z['mod10'])
    if refresh:sr['sd']=B['sd'][m]
    mc=sr['maskctrl']
    for v,key in [('shuffle_delta','shuffled_pair3'),('mask_delta','mask_only3')]:
        delta=round(mc[key]['dice']-mc['target_switch3']['dice'],2)
        if refresh:M['mask_controls'][name][v]=delta
        assert M['mask_controls'][name][v]==delta
if refresh:
    save('supplement',S)
    save('plotdata',P)
    save('mask_results',M)
complete=[M['keys'][k] for k in M['vlms']]
mat=np.array([[R[m]['rm5'],R[m]['flip'],R[m]['box'],R[m]['gain'],A[m]['1']['mod10'],R[m]['neg1']['correct']] for m in complete])
corr=stats.spearmanr(mat,axis=0).statistic
poly,sam='qwen3-vl-8b','qwen3-vl-8b-sam2.1'
def paired(x,y,k,unit):
    if unit=='query':return stats.wilcoxon(V[x][k]['query'],V[y][k]['query']).pvalue
    arr=[[A[m][k][unit][t] for t in (tids if unit=='t' else mods)] for m in [x,y]]
    if unit=='m':
        from itertools import product
        diff=np.subtract(*arr)
        diff=diff[diff!=0]
        weights=stats.rankdata(abs(diff))
        observed=abs(np.sign(diff)@weights)
        return float(np.mean(np.abs(np.array(list(product((-1,1),repeat=len(diff))))@weights)>=observed))
    return stats.wilcoxon(*arr).pvalue
tests={k:[paired(poly,sam,k,u) for u in ['query','t','m']] for k in A[poly]}
rv,pv=stats.pearsonr(*[[A[m]['3']['t'][t] for t in tids] for m in [poly,sam]])
raw=np.array([paired(x,y,'3','m') for x,y in [(poly,sam),('gemini-4-neon','gemini-nano-banana-3'),('seggpt','universeg')]])
order=np.argsort(raw)
adj=np.maximum.accumulate(raw[order]*np.arange(3,0,-1))[np.argsort(order)]
for m,g in D['full'].items():
    for k,sub in g.items():
        for label,b in sub.items():
            x=np.array([A[m][k]['t'][t] for t in tids])
            y=np.array([b['t'][t] for t in tids])
            assert abs(stats.spearmanr(x,y).statistic-b['rho'])<1e-10 and abs(np.mean(abs(x-y))-b['mae'])<1e-9
assert sum(z['changes'] for a in A.values() for z in a.values())==7
assert len(B['negative'])==9 and all(z['counts']['0']==z['counts']['0.01']==z['counts']['0.05'] for x in B['negative'].values() for z in x.values())
if __name__=='__main__':
    print('Verified',sum(map(len,A.values())),'system/shot cells and 24 full-set comparisons')
    print('Map to Reject',corr.round(2))
    print('SAM by shot',tests,'Pearson',rv,pv,'Holm',adj)
