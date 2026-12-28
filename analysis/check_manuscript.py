"""Compare the numerical entries of the revised LaTeX tables with stored results."""
from check_results import *
from collections import Counter
from itertools import product
import re, sys
tex_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (base.parent / 'main.tex')
if not tex_path.exists():
    raise SystemExit(
        f'Manuscript TeX not found at {tex_path}. '
        'Pass the path to main.tex as an argument, or run `python analysis/check_results.py --bootstrap` for standalone offline verification.'
    )
tex = tex_path.read_text()
paired_data=read('paired')
def rows(label):
    block=tex.split(r'\label{tab:'+label+'}')[1].split(r'\end{table')[0]
    return [s.strip().rstrip('\\').strip().split(' & ') for s in block.splitlines() if ' & ' in s and s.rstrip().endswith('\\\\')]
def model_rows(label):
    return [r for r in rows(label) if r[0] in ids]
def number(s):
    return float(re.findall(r'[+-]?\d+(?:\.\d+)?',s)[0])
def compare(s,x,digits=2):
    assert abs(number(s)-x)<=.50001*10**(-digits),(s,x)
assert len(re.findall(r'\\label\{tab:',tex))==26
assert len(re.findall(r'\\label\{fig:',tex))==6
assert list(dict.fromkeys(re.findall(r'\\ref\{fig:(.*?)\}',tex)))==['overview','synthesis','paired_cases','drivers','agreement','gallery']
assert len(tex.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].split())<=250
assert sum(len(v['query']) for x in V.values() for v in x.values())==7550
assert all(z['cases'][2]==0 for z in D['splits'].values()) and len(D['splits'])==23
assert sum(v['3']['n']==84 for v in G['models'].values())==6
assert len(model_rows('delineation'))==13
for r in model_rows('delineation'):
    m=ids[r[0]]
    z=A[m]
    for i,k in enumerate(['0','1','3','5'],3):
        if k in z:compare(r[i],z[k]['mod10'])
        else: assert r[i]=='---'
    best=max((v for k,v in z.items() if k!='0'),key=lambda b:b['mod10'])
    compare(r[7],best['mod10'])
    assert np.allclose([float(i) for i in re.findall(r'\d+\.\d+',r[7])][1:],best['ci'])
    for s,x in zip(r[8:13],[best['tgt43'],best['orig9'],best['m']['Pathology']]+best.get('delta',[])):compare(s,x)
    compare(r[14],best['assd_mod'],1)
    compare(r[15],best['n_invalid']*100/151,1)
for r in model_rows('a2_per_modality'):
    z=A[ids[r[0]]]['3']
    for s,x in zip(r[2:],[z['m'][m] for m in mods[:-1]]+[z['t']['glas_gland'],z['t']['monuseg_nuclei'],z['mod10'],z['tgt43']]):compare(s,x)
for r in model_rows('safety_morphometry'):
    m=ids[r[0]]
    compare(r[5],mean(B['sd'][m].values()))
    compare(r[6],B['matched_sd'][m])
    g=G['models'][m]['3']
    if g['n']:compare(r[9],g['axis_specific'])
    else:assert r[9]=='---'
assert len(model_rows('controls'))==26
for r in model_rows('controls'):
    m=ids[r[0]]
    if len(r)==11:
        for j,k in [(8,'shuffle_delta'),(10,'mask_delta')]:compare(r[j],M['mask_controls'][r[0]][k])
    else:
        z=A[m]['3']
        for s,x in zip(r[1:],[z['mod10'],B['dev_excluded'][m][3],z['no_fdg'],z['positive'],z['distances']['all'][1],z['distances']['both_nonempty'][1],z['distances']['both_nonempty'][0]]):compare(s,x)
target_rows=[r for r in rows('a6_full43') if r[0] in mods]
assert len(target_rows)==43
for t,r in zip(tids,target_rows):
    values=[A[m]['3']['t'][t] for m in ['gpt-6.3-astra','gemini-4-neon','gemini-nano-banana-3','seggpt','universeg']]+[D['full'][m]['3']['all_record']['t'][t] for m in ['seggpt','universeg']]
    for x,y in zip(r[3:],values):compare(x,y,1)
for r in model_rows('ranks'):
    v=D['full'][ids[r[0]]][r[1]]
    for j,key in [(2,'all_record'),(5,'disjoint_record')]:
        compare(r[j],v[key]['rho'],4)
        compare(r[4 if j==2 else 6],v[key]['mae'])
for r in model_rows('foreground'):
    v=B['negative'][ids[r[0]]]['3']
    assert int(r[2])==v['n']
    compare(r[4],v['valid_mean'],3)
assert len(model_rows('switch_transitions'))==13 and len(model_rows('neg_transitions'))==9
for r in model_rows('switch_transitions'):
    m=ids[r[0]]
    p=np.array(paired_data['switch'][m])
    x,y=p.min(axis=2).T
    ns=[sum((x>0)&(y>0)),sum((x>0)&(y<0)),sum((x>0)&(y==0)),sum((x<=0)&(y>0)),sum((x<=0)&(y<=0))]
    assert ns==list(map(int,r[1:6])),(m,ns,r)
    n=sum(ns[1:4])
    compare(r[6],stats.binomtest(ns[3],n).pvalue if n else 1,3)
    for j in [0,1]:compare(r[j+7],p[:,j].mean())
    assert [int(r[9]),int(r[10])]==[B['switch'][m]['1']['both50'],B['switch'][m]['3']['both50']],(m,r)
for r in model_rows('neg_transitions'):
    m=ids[r[0]]
    counts=Counter(x for q in paired_data['negative'][m].values() for x in q)
    assert [counts[i+j] for i,j in product('RFU',repeat=2)]==list(map(int,r[1:]))
for r,v in zip(rows('task_rank_corr')[-6:],corr):
    for s,x in zip(r[1:],v):compare(s,x)
assert '13.74\\%' not in tex, 'Stale legacy Qwen3-VL-8B 3-shot value 13.74% found in main.tex'
assert not re.search(r'\bversus\b',tex,re.I), 'Disallowed word versus found in main.tex'
assert '—' not in tex, 'Em-dash found in main.tex'
body_prose=re.sub(r'\\begin\{(?:figure|table|equation)\*?\}.*?\\end\{(?:figure|table|equation)\*?\}','',tex,flags=re.S)
bad_parens=[m.group(0) for m in re.finditer(r'\([^()]{1,180}\)',body_prose) if re.search(r'(?:p\s*=|p\s*<|r\s*=|\\rho|pp\b|n\s*=|mm\b|\%)',m.group(0)) and not re.fullmatch(r'\((?:HD95|pp|Fig\.[^()]+|Figs\.[^()]+|Table[^()]+|Tables[^()]+|Sections?[^()]+|Eq\.[^()]+)\)',m.group(0))]
assert not bad_parens, f'Parenthetical numeric/stat items in body prose: {bad_parens}'
print('PASS. Manuscript values, 43 target rows, 13 switching transitions (incl. strict >=50%), 81 negative transitions, 36 rank entries and prose invariants.')
