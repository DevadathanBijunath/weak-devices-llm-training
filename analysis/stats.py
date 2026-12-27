"""Paired comparisons with 95% confidence intervals (t distribution), over the seeds both setups share.
Usage: python stats.py [results folder]"""
import json, os, sys, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'experiments', 'results', '2026-12-22-sim', 'many')
by = {}
for f in os.listdir(SRC):
    if f.endswith('.json'): r = json.load(open(os.path.join(SRC, f))); by.setdefault(r['arm'], {})[r['seed']] = r['loss'][str(r['steps'])]
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}
def pair(a, b):
    s = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    if len(s) < 2: return print(f'{a:36} vs {b:22}: fewer than 2 shared seeds')
    d = [by[a][k] - by[b][k] for k in s]; m = st.mean(d); h = T95[len(d) - 1] * st.stdev(d) / len(d) ** 0.5
    verdict = 'better' if m + h < 0 else 'worse' if m - h > 0 else 'no clear difference'
    print(f'{a:36} vs {b:22}: {m:+.4f} (95% CI {m - h:+.4f} to {m + h:+.4f}), {len(d)} seeds, {sum(x < 0 for x in d)} lower -> {verdict}')
for a in ('strong + 1 weak, add', 'strong + 2 weak, add', 'strong + 4 weak, add', 'strong + 8 weak, add', 'strong + 1 weak, average', 'strong + 2 weak, average',
          'strong + 4 weak, average', 'strong + 8 weak, average', 'strong + 4 weak, hybrid', 'strong + 8 weak, hybrid', 'strong + 4 weak, hybrid, gain 0.5',
          'strong + 1 weak at 25/50, add', 'strong + 1 weak at 25/50, average', 'strong + 1 weak at 37/50, add', 'strong + 1 weak at 37/50, average',
          'two strong, average', 'one, 2500 steps', 'one, 3000 steps', 'one, 2000 steps, momentum 0.7',
          'strong + 1 weak, average, momentum 0.7', 'strong + 2 weak, average, momentum 0.7', 'strong + 4 weak, average, momentum 0.7', 'strong + 8 weak, average, momentum 0.7'):
    pair(a, 'one, 2000 steps')
for a in ('teach 2 per round', 'teach 4 per round', 'teach 8 per round', 'teach 2, share 0.5'): pair(a, 'teach 0 (control)')
pair('teach 0 (control)', 'one, 2000 steps')
for a in ('strong + 4 weak, average, momentum 0.7', 'strong + 8 weak, average, momentum 0.7'): pair(a, 'one, 2000 steps, momentum 0.7')
