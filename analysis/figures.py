"""Makes the paper's figures and a CSV of every result from network/results/2026-12-22-sim/many.
Usage: python figures.py [results folder] [output folder]   (needs matplotlib, numpy)"""
import csv, json, os, sys, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'experiments', 'results', '2026-12-22-sim', 'many')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'assets'); os.makedirs(OUT, exist_ok=True)
R = [json.load(open(os.path.join(SRC, f))) for f in sorted(os.listdir(SRC)) if f.endswith('.json')]
final = lambda r: r['loss'][str(r['steps'])]
by = {}
for r in R: by.setdefault(r['arm'], {})[r['seed']] = final(r)

with open(os.path.join(OUT, 'results.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['setup', 'seed', 'final score', 'steps of the strong device', 'seconds to simulate'])
    for r in sorted(R, key=lambda r: (r['arm'], r['seed'])): w.writerow([r['arm'], r['seed'], final(r), r['steps'], r['seconds']])

def ms(arm):
    v = list(by.get(arm, {}).values()); return (st.mean(v), st.stdev(v) if len(v) > 1 else 0, len(v)) if v else None

# Figure 1: score against the number of weak devices, one line per combining rule
plt.figure(figsize=(5, 3.4)); alone = ms('one, 2000 steps')
for rule, mark in (('average', 'o'), ('add', 's'), ('hybrid', '^'), ('average, momentum 0.7', 'D')):
    xs, ys, es = [], [], []
    for n in (1, 2, 4, 8):
        m = ms(f'strong + {n} weak, {rule}') or (ms(f'strong + {n} weak, add') if rule == 'hybrid' and n == 1 else None)   # hybrid = add for one weak device
        if m: xs.append(n); ys.append(m[0]); es.append(m[1])
    a0 = ms('one, 2000 steps, momentum 0.7') if 'momentum' in rule else alone   # momentum line starts from the strong device alone with momentum
    if a0: xs, ys, es = [0] + xs, [a0[0]] + ys, [a0[1]] + es
    if len(xs) > 1: plt.errorbar(xs, ys, yerr=es, marker=mark, capsize=3, label=rule)
for steps, ls in ((2500, ':'), (3000, '--')):
    m = ms(f'one, {steps} steps')
    if m: plt.axhline(m[0], color='grey', ls=ls, lw=1, label=f'strong device alone, {steps} steps')
off = ms('strong + 8 weak, add')
if off: plt.annotate(f'add, 8 weak: {off[0]:.2f} (off scale)', xy=(8, 1.0), xycoords=('data', 'axes fraction'), xytext=(2.2, 0.93), textcoords=('data', 'axes fraction'), fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.7))
plt.xscale('symlog', linthresh=1); plt.xticks([0, 1, 2, 4, 8], ['0', '1', '2', '4', '8'])
plt.xlabel('weak devices (each a quarter of the strong one\'s speed)'); plt.ylabel('held-out loss (lower is better)')
lo = min([alone[0]] if alone else [1.7]) - 0.08; plt.ylim(lo, lo + 0.25); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig1_weak_devices.png'), dpi=200)

# Figure 2: the job of one weak device
jobs = [('stay out', 'teach 0 (control)'), ('train whole model', 'strong + 1 weak, add'), ('teach, 2 batches', 'teach 2 per round'),
        ('teach, 4 batches', 'teach 4 per round'), ('teach, 8 batches', 'teach 8 per round')]
jobs = [(a, b, ms(b)) for a, b in jobs if ms(b)]
if jobs:
    plt.figure(figsize=(5, 3)); y = range(len(jobs))
    plt.barh(list(y), [j[2][0] for j in jobs], xerr=[j[2][1] for j in jobs], capsize=3, color='#4a7ab8')
    plt.yticks(list(y), [f'{j[0]} (n={j[2][2]})' for j in jobs]); lo = min(j[2][0] for j in jobs) - 0.03; plt.xlim(lo, lo + 0.08)
    plt.xlabel('held-out loss (lower is better)'); plt.gca().invert_yaxis(); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig2_jobs.png'), dpi=200)

print(f'{len(R)} results; wrote', ', '.join(sorted(os.listdir(OUT))))
for a in sorted(by): m = ms(a); print(f'  {a:32} {m[0]:.4f} +- {m[1]:.4f} (n={m[2]})')

# Figure 3: how much of one weak device's work counts, against its speed (worth read off the strong-alone runs, per seed)
import numpy as np
curve = {}
for r in R:
    if r['arm'].startswith('one, ') and r['arm'].endswith(' steps'): curve.setdefault(r['seed'], []).append((r['steps'], final(r)))
def worth(seed, v):
    c = sorted(curve.get(seed, []))
    if len(c) < 2: return None
    xs = [np.log(s) for s, _ in c]; ys = [l for _, l in c]
    j = next((j for j in range(len(c) - 1) if ys[j + 1] <= v <= ys[j]), 0 if v > ys[0] else len(c) - 2)
    return float(np.exp(xs[j] + (v - ys[j]) / (ys[j + 1] - ys[j]) * (xs[j + 1] - xs[j])))
pts = {}
for rule in ('add', 'average'):
    for n, arm in ((12, f'strong + 1 weak, {rule}'), (25, f'strong + 1 weak at 25/50, {rule}'), (37, f'strong + 1 weak at 37/50, {rule}')) + (((50, 'two strong, average'),) if rule == 'average' else ()):  # add with an equal device is a sum (server step 2): not run
        c = [(worth(s, v) - 2000) / (n * 40) for s, v in by.get(arm, {}).items() if worth(s, v)]
        if c: pts.setdefault(rule, []).append((n / 50, st.mean(c), st.stdev(c) if len(c) > 1 else 0))
if pts:
    plt.figure(figsize=(4.6, 3.2))
    for rule, p in pts.items(): plt.errorbar([a for a, _, _ in p], [b * 100 for _, b, _ in p], yerr=[e * 100 for _, _, e in p], marker='o', capsize=3, label=rule)
    plt.axhline(0, color='grey', lw=1); plt.xlabel('weak device speed (share of the strong device)'); plt.ylabel('weak device work that counted (%)')
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig3_speed.png'), dpi=200)
    for rule, p in pts.items(): print('  fig3', rule, [(a, round(b * 100, 1)) for a, b, _ in p])

# Figure 4: why weak devices count for little: update length and direction per round (seed 1; network/results/2026-12-22-sim/trace.py)
TR = os.path.join(HERE, '..', 'experiments', 'results', '2026-12-22-sim', 'trace.json')
if os.path.exists(TR):
    tr = json.load(open(TR)); a = np.array(tr['strong + 2 weak']); e = np.array(tr['two equal']); x = np.arange(1, len(a) + 1)
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    l.plot(x, a[:, 0], label='strong device'); l.plot(x, a[:, 1], label='quarter-speed device'); l.plot(x, e[:, 1], ls='--', label='second equal device')
    l.set_xlabel('round'); l.set_ylabel('size of update (L2 norm)'); l.legend(fontsize=7)
    r.plot(x, a[:, 3], label='quarter-speed vs strong'); r.plot(x, e[:, 2], ls='--', label='equal vs strong')
    r.set_xlabel('round'); r.set_ylabel('cosine to strong device'); r.axhline(0, color='grey', lw=1); r.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig4_update_length.png'), dpi=200)
    print('  fig4 mean length ratio weak/strong %.2f, equal/strong %.2f; mean cosine weak %.2f, equal %.2f' % ((a[:, 1] / a[:, 0]).mean(), (e[:, 1] / e[:, 0]).mean(), a[:, 3].mean(), e[:, 2].mean()))

# Figure 5: the outer momentum value, with 4 weak devices (momentum 0 from 'many'; 0.5/0.7/0.9 from the Victus rerun, mom-sweep-victus)
MS = os.path.join(HERE, '..', 'experiments', 'results', '2026-12-22-sim', 'mom-sweep-victus')
if os.path.isdir(MS):
    sw = {}
    for f in os.listdir(MS):
        if f.endswith('.json'): r = json.load(open(os.path.join(MS, f))); sw.setdefault(r['mom'], {})[r['seed']] = final(r)
    sw[0.0] = by.get('strong + 4 weak, average', {})
    al = by.get('one, 2000 steps', {}); moms = sorted(sw)
    d = [[sw[m][s] - al[s] for s in (1, 2, 3) if s in sw[m] and s in al] for m in moms]
    plt.figure(figsize=(4.6, 3.2)); plt.axhline(0, color='grey', lw=1, label='strong device alone')
    for k, m in enumerate(moms): plt.scatter([m] * len(d[k]), d[k], color='#4a7ab8', s=14, alpha=0.6)
    plt.plot(moms, [st.mean(x) for x in d], marker='o', color='#1f4e8c', label='strong + 4 weak, average (mean of 3 seeds)')
    plt.xlabel('outer momentum'); plt.ylabel('change in held-out loss vs alone\n(lower is better)'); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig5_momentum.png'), dpi=200)
    print('  fig5', [(m, round(st.mean(x), 4)) for m, x in zip(moms, d)])
