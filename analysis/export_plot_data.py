"""Export the numerical summaries and illustrated queries from the benchmark root."""
from pathlib import Path
import json
from collections import defaultdict, Counter
def strict_dice(r):
 return r['metrics']['dice'] if r['api_ok'] and r['parse_status'] in ('ok','empty_mask') else 0.0
def read(path):
 with open(path) as f:
  for line in f:
   if line.strip(): yield json.loads(line)
def man(n):return read('benchmark_manifests/'+n+'.jsonl')
def ids(name):return set(e['episode_id'] for e in man(name))
def records(model,runs,allowed=None):
 out={}
 for run in runs:
  for f in sorted((Path('predictions')/run/model).glob('predictions*.jsonl')):
   for rec in read(f):
    k=rec['episode_id']
    if allowed is not None and k not in allowed:continue
    if k not in out or rec.get('api_ok'):out[k]=rec
 return list(out.values())
models='gpt-6.3-astra gemini-4-neon gemini-nano-banana-3 gpt-image-2.6-sunburst qwen-image-edit-2511 seggpt universeg qwen3.8-27b sage-s2.1-flash qwen3-vl-8b-sam2.1 medgemma-2-e4b qwen3-vl-32b qwen3-vl-8b'.split()
modalities='CT MR PET Fundus OCT Dermoscopy X-ray Endoscopy Ultrasound Pathology'.split()
main_runs=['stage2_balanced','stage2_core','full_6737']
lean='stage2_lean_151_4shots'
def output(d):print(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2,default=str))

from statistics import mean
import numpy as np
from medicl_bench.config import TARGETS_43
from medicl_bench.data_io import load_manifest_index,load_case_2d
from functools import lru_cache
from PIL import Image
import base64, io, cv2

# From the project evaluation code in scripts/run_multitask.py
def _mask_to_gt_boxes_norm(mask: np.ndarray) -> list[list[int]]:
    """Extract normalized [x1, y1, x2, y2] in [0, 1000] tight bounding boxes from a binary mask."""
    h, w = mask.shape
    if not mask.any():
        return []
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        if area < 4:
            continue
        x1 = int(round(x / max(1, w - 1) * 1000))
        y1 = int(round(y / max(1, h - 1) * 1000))
        x2 = int(round((x + bw - 1) / max(1, w - 1) * 1000))
        y2 = int(round((y + bh - 1) / max(1, h - 1) * 1000))
        boxes.append((area, [x1, y1, x2, y2]))
    boxes.sort(key=lambda t: t[0], reverse=True)
    return [b for _, b in boxes[:15]]



idx=lru_cache(None)(load_manifest_index)
def get_image(e,entry):
    i=idx(entry.get('dataset',e['dataset']))
    im,mask,_=load_case_2d(entry,e['modality'],i.get(entry['sample_id']) or i.get(entry['case_id']))
    f=io.BytesIO()
    p=Image.fromarray(im)
    p.thumbnail((480,480))
    p.save(f,format="PNG")
    return base64.b64encode(f.getvalue()).decode(),_mask_to_gt_boxes_norm(mask)
labels,boxes,neg='task1_cls','task2_det','task4_neg_safety'
lm,bm,nm=[{e['episode_id']:e for e in man(k)} for k in [labels,boxes,neg]]
V=['gemini-4-neon','gpt-6.3-astra','sage-s2.1-flash','qwen3-vl-32b','qwen3-vl-8b','medgemma-2-e4b']
G=defaultdict(dict)
swq=defaultdict(list)
for k,e in bm.items():
    if e['control_mode']=='target_switch':
        swq[(e['extra_meta']['switch_pair'],e['query']['case_id'],e['query']['slice_idx'])].append(k)
assert len(swq)==10
queries=list(swq.values())
def means(g):
    return {k: mean(z) for k,z in g.items()}
def bymode(rows,f):
    d=defaultdict(list)
    for r in rows:d[r['modality']].append(f(r))
    return means(d)
lrec={};brec={}
for m in models:
    a=G[m]
    if m in V:
        ac={r['episode_id']:r for r in records(m,[labels],lm) if r['api_ok']}
        bb={r['episode_id']:r for r in records(m,[boxes],bm) if r['api_ok']}
        lrec[m]=ac
        brec[m]=bb
        a['label']={}
        for mode in ['standard','symbol_remap','label_flip']:
            t=[v for v in ac.values() if v['control_mode']==mode and v['shot']==1]
            a['label'][mode]=bymode(t,lambda r:100*r['correct'])
            if mode=='label_flip':
                a['outcomes']={mod:Counter('Follow' if r['correct'] else 'Original' if r['follows_original_gt'] else 'Other' if r['parse_status']=='ok' else 'Invalid' for r in t if r['modality']==mod) for mod in ['Pathology','Dermoscopy']}
        a['named']={}
        for sh in [0,1,3,5]:
            std=[r for r in bb.values() if r['control_mode']=='standard' and r['shot']==sh]
            a['named'][sh]=dict(n=len(std),iou=mean(r['metrics']['union_box_iou'] for r in std),mod=bymode(std,lambda r:r['metrics']['union_box_iou']),hit=mean(r['metrics']['hit_50']*100 for r in std),center=mean(r['metrics']['center_hit']*100 for r in std))
        a['switch']=[[bb[q]['switch_box_gain'] for q in qs]for qs in queries]
        a['pair']=[sum(min(v)>0 for v in a['switch'][i:i+2])*50 for i in range(0,10,2)]
    if m in V+['gpt-image-2.6-sunburst','seggpt','universeg']:
        a['neg']={}
        for sh in [1,3]:
            rr=[r for r in records(m,[neg],nm) if r['shot']==sh and r['api_ok']]
            a['neg'][sh]=dict(mod=bymode(rr,lambda r:100*int(r['parse_status'] in ['ok','empty_mask'] and r['rejected_correctly'])),area=sorted(r['fp_area_pct'] for r in rr),validarea=sorted(r['fp_area_pct'] for r in rr if r['parse_status'] in ['ok','empty_mask']))
    a['mask']={}
    for sh in ([1,3,5] if m in ("seggpt","universeg") else [0,1,3,5]):
        rows=[r for r in records(m,main_runs,ids(lean)) if r['shot']==sh]
        assert len(rows)==151
        p=defaultdict(list);t=defaultdict(list);mod=defaultdict(list)
        for r in rows:p[r['modality'],r['target_id'],r['patient_id']].append(strict_dice(r))
        for (mo,ta,_),v in p.items():t[mo,ta].append(mean(v))
        for (mo,ta),v in t.items():mod[mo].append(mean(v))
        a['mask'][sh]=dict(mod=means(mod),mod10=mean(means(mod).values()))
D=dict(info=[t[:3] for t in TARGETS_43],scores=G,examples={})
ex=D['examples']
for mod in ['Dermoscopy','Pathology']:
    ep=next(e for e in lm.values() if e['modality']==mod and e['control_mode']=='symbol_remap')
    comp=[e for e in lm.values() if e['modality']==mod and e['shot_per_class']==1 and e['query']==ep['query']]
    assert len(comp)==3
    temp=dict(images=[get_image(ep,s)[0] for s in ep['support']+[ep['query']]],conditions={})
    for e in comp:
        assert [s['image_path'] for s in e['support']]==[s['image_path'] for s in ep['support']]
        temp['conditions'][e['control_mode']]=dict(support=[s['shown_label'] for s in e['support']],answer=e['expected_label'],pred={m:lrec[m][e['episode_id']]['pred_label'] if lrec[m][e['episode_id']]['parse_status']=='ok' else 'Invalid' for m in V})
    ex[mod]=temp
ex['switch']=[]
for pairidx in [0,4,6]:
    for key in queries[pairidx]:
        e=bm[key];q,qbox=get_image(e,e['query']);s,sbox=get_image(e,e['support'][0])
        ex['switch'].append(dict(mod=e['modality'],name=e['human_name'],q=q,qbox=qbox,s=s,sbox=sbox,pred={m:dict(box=brec[m][key]['pred_boxes'],iou=brec[m][key]['metrics']['union_box_iou'],gain=brec[m][key]['switch_box_gain'],status=brec[m][key]['parse_status']) for m in V}))
ex['modalities']={mo:get_image(e,e['query'])[0] for mo in modalities for e in [next(e for e in bm.values() if e['control_mode']=='standard' and e['modality']==mo and e['shot']==1)]}
output(D)
