"""Matched outcome panels from stored benchmark predictions, with no model calls.
Run from the original benchmark root. Exports only anonymous counts, coded outcomes,
and the support and query panels for the illustrated pair.
"""
from pathlib import Path
from collections import Counter,defaultdict
import io,json,base64
import numpy as np
from PIL import Image
from medicl_bench.data_io import load_case_2d,load_manifest_index
from functools import lru_cache
def manifest(part):
 return {x['episode_id']:x for x in map(json.loads,open('benchmark_manifests/'+part+'.jsonl'))}
def records(m,parts,allow):
 out={}
 for part in parts:
  for p in sorted((Path('predictions')/part/m).glob('predictions*.jsonl')):
   for r in map(json.loads,open(p)):
    k=r['episode_id']
    if k in allow and (r.get('api_ok') or k not in out):out[k]=r
 assert set(out)==set(allow)
 return out
def image(e):
 q=e['query']
 return (q['case_id'],q['image_path'],q.get('slice_idx'))
V=['gemini-4-neon','gpt-6.3-astra','sage-s2.1-flash','qwen3-vl-32b','qwen3-vl-8b','medgemma-2-e4b']
N=V+['seggpt','universeg','gpt-image-2.6-sunburst']
nano='gemini-nano-banana-3'
S=N+[nano,'qwen3-vl-8b-sam2.1','qwen-image-edit-2511','qwen3.8-27b']
def group(A,key,val,test):
 d=defaultdict(dict)
 for k,e in A.items():
  if test(e):d[key(e)][val(e)]=k
 return list(d.values())
l=manifest('task1_cls')
n=manifest('task4_neg_safety')
c=manifest('stage2_lean_controls_226')
out={'rules':{},'negative':{},'switch':{}}
for m in V:
 a=records(m,['task1_cls'],l)
 for mo in ['Dermoscopy','Pathology']:
  groups=group(l,image,lambda e:e['control_mode'],lambda e:e['modality']==mo and e['shot_per_class']==1)
  seq=[]
  for g in groups:
   b=a[g['label_flip']]
   seq.append([int(a[g['standard']]['correct']),int(a[g['symbol_remap']]['correct']),'F' if b['correct'] else 'O' if b['follows_original_gt'] else 'T' if b['parse_status']=='ok' else 'U'])
  out['rules'].setdefault(m,{})[mo]=seq
for m in N:
 a=records(m,['task4_neg_safety'],n)
 g=group(n,lambda e:(e['target_id'],image(e)),lambda e:e['shot'],lambda e:True)
 t=defaultdict(list)
 for pair in g:
  v=[]
  for sh in [1,3]:
   b=a[pair[sh]]
   v.append('U' if b['parse_status'] not in ('ok','empty_mask') else 'F' if b['fp_area_pct']>=.05 else 'R')
  t[n[pair[1]]['target_id']].append(''.join(v))
 out['negative'][m]=t
groups=group(c,lambda e:(e['extra_meta']['switch_pair'],image(e)),lambda e:(e['shot'],e['target_id']),lambda e:e['control_mode']=='target_switch')
assert len(groups)==20 and all(len(g)==4 for g in groups)
work={}
for m in S:
 a=records(m,['stage2_balanced_controls','stage2_controls'],c);work[m]=a
 pairs=[]
 for g in groups:
  rows=[]
  for sh in (1,3):
   ordered=[(k,a[k])for (s,t),k in g.items() if s==sh]
   rows.append([float(b['switch_net_gain']) for k,b in ordered])
  pairs.append(rows)
 out['switch'][m]=pairs
idx=lru_cache(None)(load_manifest_index)
def render(e,entry,maskpath=None,check=None):
 i=idx(entry.get('dataset',e['dataset']))
 im,mask,_=load_case_2d(entry,e['modality'],i.get(entry['sample_id']) or i.get(entry['case_id']))
 mask=np.asarray(mask).astype(bool)
 ref=mask
 if maskpath:
  mask=np.asarray(Image.open(maskpath).convert('L').resize((mask.shape[1],mask.shape[0]),getattr(Image,"Resampling",Image).NEAREST))>=128
  calc=200*np.logical_and(mask,ref).sum()/(mask.sum()+ref.sum())
  assert abs(calc-check)<.015,(calc,check)
 rgb=np.asarray(Image.fromarray(im).convert('RGB')).copy()
 color=(224,38,101) if maskpath else (76,211,103)
 rgb[mask]=np.round(rgb[mask]*.36+.64*np.array(color)).astype(np.uint8)
 f=io.BytesIO();p=Image.fromarray(rgb);p.thumbnail((420,420));p.save(f,format='PNG')
 return base64.b64encode(f.getvalue()).decode()
def num(gs):return sum(v>0 for v in gs)
loss=[i for i,p in enumerate(out['switch'][nano]) if num(p[0])==2 and num(p[1])==1]
idx0=next(i for i in loss if min(out["switch"][nano][i][1])<0)
g=groups[idx0]
case=[]
for sh,t in g:
 if sh!=1:continue
 e=c[g[1,t]]
 r=dict(name=e['human_name'],modality=e['modality'],support=render(e,e['support'][0]),query=render(e,e['query']),masks={})
 for m in [nano,'gemini-4-neon']:
  r['masks'][m]=[]
  for K in [1,3]:
   k=g[K,t];b=work[m][k]
   r['masks'][m].append(dict(overlay=render(c[k],c[k]['query'],b['mask_path'],b['metrics']['dice']),gain=b['switch_net_gain'],dice=b['metrics']['dice']))
 case.append(r)
out['case']=case
out['case_index']=idx0
out['agreement']={}
b=manifest('task2_det')
for m in V:
 lr=records(m,['task1_cls'],l)
 br=records(m,['task2_det'],b)
 nr=records(m,['task4_neg_safety'],n)
 out['agreement'][m]=[
 [int(lr[k]['correct']) for k,e in l.items() if e['control_mode']=='symbol_remap'],
 [int(lr[k]['correct']) for k,e in l.items() if e['control_mode']=='label_flip'],
 [br[k]['metrics']['union_box_iou'] for k,e in b.items() if e['control_mode']=='standard' and e['shot']==1],
 [br[k]['switch_box_gain'] for k,e in b.items() if e['control_mode']=='target_switch'],
 [int(nr[k]['parse_status'] in ('ok','empty_mask') and nr[k]['fp_area_pct']<.05) for k,e in n.items() if e['shot']==1]]
print(json.dumps(out,allow_nan=False))
