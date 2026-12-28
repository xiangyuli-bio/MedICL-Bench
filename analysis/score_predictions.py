"""Recompute the label, box, negative-slice and exploratory post hoc summaries.
Run from the benchmark root containing benchmark_manifests and predictions.
Only aggregate counts and scores are printed.
"""
from pathlib import Path
import json
from collections import defaultdict, Counter
from statistics import mean

def read(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def man(n):
    return read('benchmark_manifests/' + n + '.jsonl')

def ids(name):
    return set((e['episode_id'] for e in man(name)))

def records(model, runs, allowed=None):
    out = {}
    for run in runs:
        for f in sorted((Path('predictions') / run / model).glob('predictions*.jsonl')):
            for rec in read(f):
                k = rec['episode_id']
                if allowed is not None and k not in allowed:
                    continue
                if k not in out or rec.get('api_ok'):
                    out[k] = rec
    return list(out.values())
models = ['gemini-4-neon', 'gpt-6.3-astra', 'sage-s2.1-flash', 'qwen3-vl-32b', 'qwen3-vl-8b', 'medgemma-2-e4b', 'seggpt', 'universeg', 'gpt-image-2.6-sunburst']

def summarize():
    met = {}
    for m in models:
        a = [r for r in records(m, ['task1_cls'], ids('task1_cls')) if r.get('api_ok') and 'task_id' in r]
        b = records(m, ['task2_det'], ids('task2_det'))
        d = records(m, ['task4_neg_safety'], ids('task4_neg_safety'))
        assert len(d) == 64
        M = {}
        if m in models[:6]:
            ct = {r['episode_id']: r for r in man('task1_cls')}

            def k(q):
                x = q['query']
                return (q['task_id'], x.get('case_id'), x.get('image_path'), x.get('slice_idx'))

            def mapping(mode):
                rows = [r for r in a if r.get('api_ok') and r['control_mode'] == mode and (r['shot'] == 1)]
                return {k(ct[r['episode_id']]): r for r in rows}
            (ss, rm, fl) = [mapping(mode) for mode in ['standard', 'symbol_remap', 'label_flip']]
            assert len(fl) == 50 and len(ss) == len(rm) == 98 and (set(fl) <= set(ss) == set(rm))

            def macro(queries, data, fn):
                gg = defaultdict(list)
                for i in queries:
                    gg[i[0]].append(fn(data[i]))
                return round(mean((mean(x) for x in gg.values())) * 100, 4)
            correct = lambda r: r['correct']
            M['paired_labels'] = {}
            for t in sorted(set(q[0] for q in fl)):
                keys=[q for q in fl if q[0]==t]
                counts=Counter((bool(rm[q]['correct']),bool(fl[q]['correct'])) for q in keys)
                M['paired_labels'][t]=[counts[x] for x in [(1,1),(1,0),(0,1),(0,0)]]
            M['std5'] = macro(ss, ss, correct)
            M['rm5'] = macro(rm, rm, correct)
            M['std2'] = macro(fl, ss, correct)
            M['rm2'] = macro(fl, rm, correct)
            M['flip'] = macro(fl, fl, correct)
            M['prior'] = macro(fl, fl, lambda r: r['follows_original_gt'])
            M['other'] = macro(fl, fl, lambda r: int(not r['correct'] and (not r['follows_original_gt']) and (r['parse_status'] == 'ok')))
            M['invalid'] = macro(fl, fl, lambda r: int(r['parse_status'] != 'ok'))
            assert all((r['gt_label'] != r['expected_label'] for r in fl.values()))
            assert all((len({tuple((s['image_path'] for s in ct[a[i]['episode_id']]['support'])) for a in (ss, rm, fl)}) == 1 for i in fl))
            b1 = [r for r in b if r.get('api_ok') and r['shot'] == 1 and (r['control_mode'] == 'standard')]
            bsw = [r for r in b if r.get('api_ok') and r['shot'] == 1 and (r['control_mode'] == 'target_switch')]
            assert len(b1) == 33 and len(bsw) == 20
            M['box'] = round(mean((r['metrics']['union_box_iou'] for r in b1)), 4)
            M['swbox'] = round(mean((r['metrics']['union_box_iou'] for r in bsw)), 4)
            M['gain'] = round(mean((r['switch_box_gain'] for r in bsw)), 4)
            M['swprior'] = round(mean((r['other_target_iou'] for r in bsw)), 4)
            pair = defaultdict(list)
            bb = {r['episode_id']: r for r in man('task2_det')}
            for r in bsw:
                ep = bb[r['episode_id']]
                pair[ep['extra_meta']['switch_pair'], ep['query']['case_id'], ep['query']['slice_idx']].append(r)
            assert len(pair) == 10 and all((len(t) == 2 for t in pair.values()))
            assert all((len({r['target_id'] for r in t}) == 2 for t in pair.values()))
            M['directed'] = sum((r['switch_box_gain'] > 0 for r in bsw))
            M['joint'] = sum((all((r['switch_box_gain'] > 0 for r in t)) for t in pair.values()))
            M['joint50'] = sum((all((r['switch_box_gain'] > 0 and r['metrics']['hit_50'] for r in t)) for t in pair.values()))
            M['status'] = Counter((r.get('parse_status') for r in bsw))
        if d:
            for sh in (1, 3):
                g = [r for r in d if r.get('api_ok') and r['shot'] == sh and ('rejected_correctly' in r)]
                assert len(g) == 32 and all(((r['fp_area_pct'] < 0.05) == bool(r['rejected_correctly']) == bool(r['pred_empty']) for r in g))
                bad = [r for r in g if r['parse_status'] not in ('ok', 'empty_mask')]
                assert all((r['pred_empty'] for r in bad))
                nh = sum((1 - r['rejected_correctly'] for r in g))
                nv = len(g) - len(bad)
                M['neg' + str(sh)] = dict(n=len(g), h=nh, bad=len(bad), v=nv, correct=nv - nh, fp=round(mean((r['fp_area_pct'] for r in g)), 5), hvalid=round(100 * nh / nv, 3), validreject=round(100 * (nv - nh) / len(g), 3))
        met[m] = M
    return met

def matched_recognition():
    (m1, m2) = ('gpt-6.3-astra', 'qwen3-vl-8b')
    T = {e['episode_id']: e for e in man('task1_cls')}

    def preds(m):
        p = defaultdict(dict)
        for t in records(m, ['task1_cls'], ids('task1_cls')):
            if t.get('shot') != 1 or t.get('task_id') not in ['cls_isic2017', 'cls_glas_grade']:
                continue
            q = T[t['episode_id']]['query']
            p[t['task_id'], q['case_id'], q.get('slice_idx')][t['control_mode']] = t
        return p
    (a, b) = (preds(m1), preds(m2))
    g = defaultdict(Counter)
    for i in a:
        if not (a[i]['standard']['correct'] and b[i]['standard']['correct']):
            continue
        name = i[0]
        g[name]['N'] += 1
        for (m, k) in [(m1, a), (m2, b)]:
            for mode in ['label_flip', 'symbol_remap']:
                g[name][m + '_' + mode] += k[i][mode]['correct']
            g[name][m + '_orig'] += k[i]['label_flip']['follows_original_gt']
    return g
if __name__ == '__main__':
    print(json.dumps(dict(raw=summarize(), matched=matched_recognition()), indent=2, allow_nan=False))
