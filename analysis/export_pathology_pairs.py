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
allowed=[e['episode_id'] for e in man(lean) if e['modality']=='Pathology' and e['shot']==3]
assert len(allowed)==12
out={}
for model in ['gemini-4-neon','gemini-nano-banana-3']:
    scores={r['episode_id']:strict_dice(r) for r in records(model,main_runs,set(allowed))}
    out[model]=[scores[e] for e in allowed]
print(json.dumps(out))
