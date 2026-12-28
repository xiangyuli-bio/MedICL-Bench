"""Additional paired and sensitivity checks. Exports only summary statistics."""
from audit_archive import *
from scipy.stats import binomtest
from statistics import pstdev
lean=manifest('stage2_lean_151_4shots')
dev={query(e) for e in manifest('stage1_dev_88').values()}
ctrl=manifest('stage2_lean_controls_226')
stab=manifest('stage2_lean_stability_44')
negative=manifest('task4_neg_safety')
C=manifest('task1_cls')
out={'dev_excluded':{},'sd':{},'negative':{},'switch':{},'changed':{},'retries':{},'probe_keys':{}}
for name,seq in [('Lean',lean),('classification',C),('grounding',manifest('task2_det')),('controls',ctrl),('negative',negative),('stability',stab)]:
    def key(r,e):return r.get('dataset',e.get('dataset')),r['patient_id']
    bad=sum(key(e['query'],e) in {key(s,e) for s in e['support']} for e in seq.values())
    out['probe_keys'][name]=[len(seq),bad]
for m in models:
    rec=records(m,['stage2_balanced','stage2_core','full_6737'],lean)
    if m in models[:3]+[models[5]]:
        rows=[r for r in read('predictions/stage2_balanced/'+m+'/predictions.jsonl') if r['episode_id'] in lean]
        first={}
        for r in rows:first.setdefault(r['episode_id'],r)
        out['retries'][m]=[len(rows),sum(not r['api_ok'] for r in first.values()),sum(not r['api_ok'] for r in rec.values())]
    remaining=[r for k,r in rec.items() if r['shot']==3 and query(lean[k]) not in dev]
    sub=summarize(grouped(remaining))
    out['dev_excluded'][m]=[len(remaining),len(sub['t']),len(sub['m']),sub['mod10']]
    out['changed'][m]=[dict(shot=r['shot'],target=r['target_id'],status=r['parse_status'],old=r['metrics']['dice'],new=dice(r)) for r in rec.values() if dice(r)!=r['metrics']['dice']]
    rs=records(m,['stage2_balanced_stability','stage2_support_stability'],stab)
    keyset={(r['target_id'],r['case_id']) for r in rs.values()}
    sf=defaultdict(dict)
    for r in list(rs.values())+[r for r in rec.values() if r['shot']==1 and (r['target_id'],r['case_id']) in keyset]:
        if r['api_ok']:sf[r['target_id']][r['fold']]=dice(r)
    out['sd'][m]={k:pstdev(v.values()) for k,v in sf.items() if set(v)==set(range(5))}
    nr=records(m,['task4_neg_safety'],negative)
    if len(nr)==64 and m not in [models[2],models[6],models[8],models[10]]:
        out['negative'][m]={}
        for sh in [1,3]:
            z=[r['fp_area_pct'] for r in nr.values() if r['shot']==sh and valid(r)]
            tab={}
            for t in [0,.01,.05,.10]:
                R=sum(x<t if t else x==0 for x in z)
                tab[str(t)]=[R,len(z)-R,32-len(z)]
            out['negative'][m][sh]=dict(counts=tab,valid_mean=avg(z),n=len(z))
    sw=records(m,['stage2_balanced_controls','stage2_controls'],ctrl)
    out['switch'][m]={}
    for sh in [1,3]:
        g=defaultdict(list)
        for k,r in sw.items():
            e=ctrl[k]
            if e['control_mode']!='target_switch' or e['shot']!=sh:continue
            q=e['query']
            g[e['modality'],q['image_path'],q.get('slice_idx')].append((r['switch_net_gain'] or 0,dice(r)))
        assert len(g)==20 and all(len(v)==2 for v in g.values())
        vals=[min(x[0] for x in v) for v in g.values()]
        out['switch'][m][sh]=dict(mean_min=avg(vals),both_above={t:sum(x>t for x in vals) for t in [0,5,10,15]},both50=sum(all(x>0 and y>=50 for x,y in v) for v in g.values()))
shared=set.intersection(*(set(z) for z in out['sd'].values()))
out['matched_sd']={m:avg(z[t] for t in sorted(shared)) for m,z in out['sd'].items()}
out['matched_targets']=sorted(shared)
labels=[]
for m in ['gpt-6.3-astra','qwen3-vl-8b']:
    rec=records(m,['task1_cls'],C)
    z=defaultdict(dict)
    for k,r in rec.items():
        e=C[k]
        if e['shot_per_class']==1:
            q=e['query']
            z[e['task_id'],q['image_path'],q.get('slice_idx')][e['control_mode']]=int(r['correct'])
    labels.append(z)
out['label']={}
for task in ['cls_isic2017','cls_glas_grade','pool']:
    z=Counter((x['label_flip'],labels[1][k]['label_flip']) for k,x in labels[0].items() if (task=='pool' or task==k[0]) and 'label_flip' in x and x['standard'] and labels[1][k]['standard'])
    v=[z[i] for i in [(1,0),(1,1),(0,1),(0,0)]]
    out['label'][task]=[v,binomtest(v[0],v[0]+v[2]).pvalue]
print(out['label'],out['probe_keys'],out['retries'],out['matched_targets'])
print(out['switch'][models[2]])
print('excluded',out['dev_excluded'])
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2,allow_nan=False))
