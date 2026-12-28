"""Derive aligned, anonymous score vectors. No image, path or patient identifiers are exported."""
from audit_archive import *
lean=manifest('stage2_lean_151_4shots')
out={}
for m in models:
    out[m]={}
    rows=records(m,['stage2_balanced','stage2_core','full_6737'],lean)
    for sh in [0,1,3,5]:
        if m in special and not sh: continue
        seq=[rows[k] for k,e in lean.items() if e['shot']==sh]
        g=grouped([r for r in rows.values() if r['shot']==sh])
        out[m][sh]=dict(query=[dice(x) for x in seq],record={t:list(v.values()) for (mo,t),v in g.items()})
        assert len(set(query(e) for e in lean.values() if e['shot']==sh))==151
        assert [query(e) for e in lean.values() if e['shot']==0]==[query(e) for e in lean.values() if e['shot']==sh]
Path(__file__).with_suffix('.json').write_text(json.dumps(out,allow_nan=False))
