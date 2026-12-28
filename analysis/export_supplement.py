from pathlib import Path
import csv, json, math
from collections import defaultdict, Counter
from decimal import Decimal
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
full='full_6737_4shots'
ctrl='stage2_lean_controls_226'
stability='stage2_lean_stability_44'
def output(d):print(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2,default=str))

from statistics import mean, stdev, pstdev
import numpy as np
from scipy.stats import wilcoxon,spearmanr
from medicl_bench.config import TARGETS_43
out={'scores':{},'intensity':json.load(open('results/fig1_dataset_stats.json'))}
ts=[t[0] for t in TARGETS_43]
cm={e['episode_id']:e for e in man(ctrl)}
vm=['gemini-4-neon','gpt-6.3-astra','sage-s2.1-flash','qwen3-vl-32b','qwen3-vl-8b','medgemma-2-e4b']
ls={e['episode_id']:e for e in man('task1_cls')}
bs={e['episode_id']:e for e in man('task2_det')}
ng={e['episode_id']:e for e in man('task4_neg_safety')}
def image(e):
 q=e['query']
 return (q['case_id'],q['image_path'],q.get('slice_idx'))
def pairs(rows,manifest,field):
 by=defaultdict(list)
 for r in rows:
  e=manifest[r['episode_id']]
  by[(e['extra_meta']['switch_pair'],image(e))].append(r)
 assert all(len(g)==2 for g in by.values())
 p=Counter()
 for g in by.values():
  p[sum(x[field]>0 for x in g)]+=1
 return [p[k] for k in [0,1,2]]
idx=ids(lean)
stids=ids(stability)
tnames=['shenzhen_lung','camus_heart','isic2017_mel_melanoma','kvasir_polyp','refuge_optic_disc','flare_organ_liver','retouch_multiple_fluids','word_liver','flare_organ_pet_liver','glas_gland','monuseg_nuclei']
examples=[next(e for e in man('stage1_dev_88') if e['target_id']==k and e['shot']==3) for k in tnames]
assert all(x['episode_id'] in idx for x in examples)
area={}
for m in models:
 h=out['scores'][m]={}
 if m in vm:
  cls=records(m,['task1_cls'],ls)
  h['standard']={}
  for sh in (0,1,3):
   gp=defaultdict(list)
   for x in cls:
    if x['shot']==sh and x['control_mode']=='standard':gp[x['task_id']].append(x['correct']*100)
   h['standard'][sh]=mean(mean(v)for v in gp.values())
  pred=defaultdict(dict)
  for x in cls:
   if x['shot']==1:pred[image(ls[x['episode_id']])][x['control_mode']]=x
  h['labels']={}
  for mod in ['Dermoscopy','Pathology']:
   g=[v for v in pred.values() if v['standard']['modality']==mod]
   assert len(g)==(30 if mod=='Dermoscopy' else 20)
   h['labels'][mod]={'total':len(g)}
   for k,sub in [('standard',[v for v in g if v['standard']['correct']]),('both',[v for v in g if v['standard']['correct'] and v['symbol_remap']['correct']])]:
    z=[v['label_flip'] for v in sub]
    h['labels'][mod][k]=dict(n=len(z),follow=sum(v['correct'] for v in z),prior=sum(v['follows_original_gt'] for v in z),bad=sum(v['parse_status']!='ok' for v in z))
  bbox=records(m,['task2_det'],bs)
  h['ground']={}
  for sh in [0,1,3,5]:
   named=[v for v in bbox if v.get('api_ok') and v['control_mode']=='standard' and v['shot']==sh]
   h['ground'][sh]=dict(n=len(named),hit=sum(v['metrics']['hit_50'] for v in named),center=sum(v['metrics']['center_hit']for v in named),iou=mean(v['metrics']['union_box_iou']for v in named),status=Counter(v['parse_status']for v in named))
  sw=[v for v in bbox if v.get('api_ok') and v['control_mode']=='target_switch']
  h['directions']=pairs(sw,bs,'switch_box_gain')
  h['overlap50']=sum(v['metrics']['hit_50']==1 and v['switch_box_gain']<=0 for v in sw)
  h['requested50']=sum(v['metrics']['hit_50']==1 for v in sw)
  h['invalidcls']=Counter(x['parse_status'] for x in cls)
 if m in vm+['seggpt','universeg','gpt-image-2.6-sunburst']:
  nr=records(m,['task4_neg_safety'],ng)
  p=defaultdict(dict)
  for x in nr:
   e=ng[x['episode_id']]
   p[(e['target_id'],image(e))][x['shot']]='U' if x['parse_status'] not in ('ok','empty_mask') else ('R' if x['fp_area_pct']<.05 else 'F')
  assert len(p)==32
  h['negative']=dict(transitions=Counter(v[1]+v[3] for v in p.values()),fp=[x['fp_area_pct'] for x in sorted(nr,key=lambda r:r['episode_id']) if x['shot']==3])
  area[m]={x['episode_id']:x['fp_area_pct'] for x in nr if x['shot']==3}
 series=records(m,main_runs,idx)
 h['shots']={}
 for sh in sorted({x['shot']for x in series}):
  rec=[x for x in series if x['shot']==sh]
  assert len(rec)==151
  pat=defaultdict(list);tg=defaultdict(list);mod=defaultdict(list)
  for x in rec:pat[x['modality'],x['target_id'],x['patient_id']].append(strict_dice(x))
  for (mo,t,_),v in pat.items():tg[t].append(mean(v))
  for t,mo,*_ in TARGETS_43:mod[mo].append(mean(tg[t]))
  h['shots'][sh]=dict(mod={k:mean(v)for k,v in mod.items()},mod10=mean(mean(v) for v in mod.values()),tgt={k:mean(v)for k,v in tg.items()},tgt43=mean(mean(v)for v in tg.values()),se={k:stdev(v)/len(v)**.5 if len(v)>1 else None for k,v in tg.items()},n={k:len(v)for k,v in tg.items()})
 h['illustrated']=[next(strict_dice(x) for x in series if x['episode_id']==e['episode_id']) for e in examples]
 sr=records(m,['stage2_balanced_stability','stage2_support_stability'],stids)
 sf=defaultdict(dict)
 sk={(r['case_id'],r['target_id']) for r in sr}
 for x in sr+[r for r in series if r['shot']==1 and (r['case_id'],r['target_id'])in sk]:
  if x['api_ok']:sf[x['target_id']][x['fold']]=strict_dice(x)
 h['sd']={t:pstdev(v.values()) for t,v in sf.items() if set(v)==set(range(5))}
 cont=records(m,['stage2_balanced_controls','stage2_controls'],cm)
 assert len(cont)==226
 h['maskctrl']={}
 for sh,condition in [(1,'target_switch'),(3,'target_switch'),(3,'shuffled_pair'),(3,'mask_only')]:
  sel=[v for v in cont if v['shot']==sh and v['control_mode']==condition]
  assert len(sel)==40
  h['maskctrl'][condition+str(sh)]=dict(dice=mean(strict_dice(v) for v in sel),missing=sum(v['switch_net_gain'] is None for v in sel))
  if all(v['switch_net_gain'] is not None for v in sel):
   h['maskctrl'][condition+str(sh)].update(gain=mean(v['switch_net_gain']for v in sel),pair=pairs(sel,cm,'switch_net_gain'))
q=area['gpt-6.3-astra'];s=area['seggpt']
assert set(q)==set(s)
out['area_test']=float(wilcoxon([q[k]-s[k] for k in sorted(q)],alternative='two-sided').pvalue)
output(out)
