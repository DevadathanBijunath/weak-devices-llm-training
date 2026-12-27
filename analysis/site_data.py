"""Writes docs/data.json for the project website: every setup's mean score, and its paired change against the strong device alone
(95% CI, t distribution). Usage: python analysis/site_data.py"""
import json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', 'experiments', 'results', '2026-12-22-sim')
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}
def load(folder, tag=''):
    by, p = {}, os.path.join(R, folder)
    if os.path.isdir(p):
        for f in os.listdir(p):
            if f.endswith('.json'): r = json.load(open(os.path.join(p, f))); by.setdefault(r['arm'] + tag, {})[r['seed']] = r['loss'][str(r['steps'])]
    return by
many = load('many'); alone = many['one, 2000 steps']
def change(seeds, base=alone):
    s = sorted(set(seeds) & set(base))
    if len(s) < 2: return None
    d = [seeds[k] - base[k] for k in s]; m = st.mean(d); h = T95[len(d) - 1] * st.stdev(d) / len(d) ** 0.5
    return dict(mean=round(m, 4), lo=round(m - h, 4), hi=round(m + h, 4), n=len(d), better=sum(x < 0 for x in d))
out = {'alone': round(st.mean(alone.values()), 4), 'weak': {}, 'momentum': {}, 'extra': {}}
for rule in ('average', 'add', 'hybrid', 'average, momentum 0.7'):
    out['weak'][rule] = {n: change(many[f'strong + {n} weak, {rule}']) for n in (1, 2, 4, 8) if f'strong + {n} weak, {rule}' in many}
out['weak']['hybrid'].setdefault(1, out['weak']['add'].get(1))   # hybrid is add for one weak device
sweep = load('mom-sweep-victus')
out['momentum'] = {'0.0': change(many['strong + 4 weak, average']), **{k.rsplit(' ', 1)[1]: change(v) for k, v in sweep.items()}}
for folder in ('extra-victus', 'medium-confirm-victus'):   # compared with baselines run on the same laptop
    got = load(folder)
    for k, v in got.items():
        base = got.get('medium: one, 2000 steps, lr 2e-3', {}) if k.startswith('medium') else got.get('one, 2000 steps', {})
        if k not in ('one, 2000 steps', 'medium: one, 2000 steps, lr 2e-3'): out['extra'][k] = change(v, base)
json.dump(out, open(os.path.join(HERE, '..', 'docs', 'data.json'), 'w'), indent=1)
print(json.dumps(out)[:600])
