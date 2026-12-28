"""Recompute physical extents where three-shot masks are archived, without model inference."""
from pathlib import Path
import numpy as np
from PIL import Image
from audit_archive import manifest, records, models, json, valid
from medicl_bench.data_io import load_manifest_index,load_case_2d
from medicl_bench.metrics import compute_binary_metrics

def dimensions(mask):
    y,x=np.where(mask)
    if not len(y):return np.zeros(2)
    return np.array([np.ptp(y)+1,np.ptp(x)+1])
def main():
    lean=manifest('stage2_lean_151_4shots')
    idx={d:load_manifest_index(d) for d in {e['dataset'] for e in lean.values()}}
    data={}
    for k,e in lean.items():
        if e['shot']!=3:continue
        q=e['query']
        meta=idx[e['dataset']][q['sample_id']]
        if not meta.get('spacing'):continue
        _,gt,sp=load_case_2d(q,modality=e['modality'],manifest_rec=meta)
        data[e['target_id'],q['case_id']]=(gt,np.array(sp))
    assert len(data)==84
    out={'n':len(data),'nonidentical_spacing':sum(int(sp[0]!=sp[1]) for gt,sp in data.values()),'unequal_at_1e-5':sum(int(not np.isclose(*sp,rtol=1e-5)) for gt,sp in data.values()),'models':{}}
    for m in models:
        rows=records(m,['stage2_balanced','stage2_core','full_6737'],lean)
        out['models'][m]={}
        for sh in ([3,5] if m=='gemini-4-neon' else [3]):
            old,new=[],[]
            for k,r in rows.items():
                key=(r['target_id'],r['case_id'])
                if key not in data or r['shot']!=sh:continue
                p=Path(r['mask_path'])
                if not p.is_file():continue
                gt,sp=data[key]
                pm=np.array(Image.open(p).convert('L'))>=128
                assert pm.shape==gt.shape
                met=compute_binary_metrics(pm,gt,tuple(sp))
                assert all(abs(met[v]-r['metrics'][v])<1e-4 for v in ('dice','assd_mm','hd95_mm')), (m,sh,key[0])
                u,v=dimensions(gt),dimensions(pm)
                old.append(abs(max(u)-max(v))*sp.mean())
                new.append(abs(max(u*sp)-max(v*sp)))
            entry={'n':len(new)}
            if len(new)==84:
                entry.update(legacy=np.mean(old),axis_specific=np.mean(new))
            out['models'][m][sh]=entry
            print(m,sh,entry,flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
