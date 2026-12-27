"""The network's training, simulated in one program: same steps, same 8-bit updates with error feedback, same combining rules and slices
as coordinator.py + trainer.py, but no sockets, so many devices fit on one computer. Devices run one after another; the time a round would
take on real hardware is worked out from each device's speed.
Usage: python sim.py <set> <output folder> <seeds> [runs at once]"""
import json, os, statistics as st, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch, common, wire

H = 50   # steps the strong device does per round

def simulate(devices, seed, steps=2000, rule='average', mom=0.0, lr=4e-3, size='small', snaps=(), H=H, gain=0.0, trace=None, check=False):
    """devices: list of dicts with steps (per round), heads (0 = whole AI), top (0 = all layers). Returns {step: flat weights} at snaps and the end."""
    torch.manual_seed(seed); full, T, B = common.build(size, seed); base = common.flat(full); sizes = common.sizes_of(full)
    err_down = np.zeros_like(base); vel = np.zeros_like(base); d = common.data('train'); out = {}; rounds = steps // H
    W = []
    for i, dv in enumerate(devices):
        m, _, _ = common.build(size, seed, dv.get('heads') or None); top = dv.get('top', 0)
        if top:
            keep = {id(p) for b in [*m.transformer.h[len(m.transformer.h) - top:], m.transformer.ln_f] for p in b.parameters()}
            for p in m.parameters(): p.requires_grad_(id(p) in keep)
        hold, train = common.slice_index(size, dv.get('heads') or None, top); up_sizes = [p.numel() for p in m.parameters() if p.requires_grad]
        W.append(dict(m=m, opt=common.optimizer(m), n=min(dv['steps'], H), hold=np.concatenate(hold), train=np.concatenate(train), up_sizes=up_sizes,
                      err=np.zeros(sum(up_sizes), np.float32), rng=np.random.default_rng([seed, i]), B=dv.get('batch') or B,
                      lrx=dv.get('lrx', 1.0), bad=dv.get('bad', '')))
    for r in range(rounds):
        acc = np.zeros_like(base); weight = np.zeros_like(base); most = 0
        for w in W:
            m, opt = w['m'], w['opt']; common.load(m, base[w['hold']]); before = common.flat(m, True)
            for i in range(w['n']):
                step = r * H + i * H // w['n']; ix = w['rng'].integers(0, len(d) - T - 1, w['B']); x, y = common.windows(d, ix, T)
                loss = m(x, y)[1]; opt.zero_grad(set_to_none=True); loss.backward()
                for q in opt.param_groups: q['lr'] = common.lr_at(step, steps, lr) * w['lrx']
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0); opt.step()
            want = common.flat(m, True) - before + w['err']; v = wire.decode(wire.encode(want, 'int8', w['up_sizes']), 'int8', w['up_sizes']); w['err'] = want - v
            if w['bad'] == 'noise': v = (w['rng'].standard_normal(len(v)) * 10 * np.linalg.norm(v) / np.sqrt(len(v))).astype(np.float32)   # broken device: random update, 10x as long
            elif w['bad'] == 'flip': v = -4 * v   # cheating device: its real update, reversed and 4x as long
            w['v'] = v; most = max(most, w['n'])
        if check:   # the coordinator's check: clip each update's per-step length to 2x the median, drop any not aimed like the median update
            L = np.median([np.linalg.norm(w['v']) / np.sqrt(w['n']) for w in W])
            for w in W:
                c = 2 * L * np.sqrt(w['n']) / (np.linalg.norm(w['v']) + 1e-12); w['v'] = w['v'] * min(1.0, c)
            med = np.median(np.stack([w['v'] / w['n'] for w in W]), axis=0)   # coordinate-wise median per step: one bad device cannot move it far
            for w in W: w['drop'] = float(w['v'] @ med) < 0.05 * np.linalg.norm(w['v']) * np.linalg.norm(med)
        for w in W:
            if w.get('drop'): continue
            acc[w['train']] += w['v'] * w['n']; weight[w['train']] += w['n']
        if trace is not None and all(len(w['train']) == len(base) for w in W):   # update sizes and directions, per round
            v0 = W[0]['v']; trace.append([float(np.linalg.norm(w['v'])) for w in W] + [float(w['v'] @ v0 / (np.linalg.norm(w['v']) * np.linalg.norm(v0) + 1e-12)) for w in W[1:]])
        if rule == 'hybrid':      # the busiest devices count fully (averaged together); the rest are averaged together and added, scaled by their share of work
            full = [w for w in W if w['n'] == most]; part = [w for w in W if w['n'] < most]; assert all(len(w['train']) == len(base) for w in W), 'hybrid: whole model only'
            avg = sum(w['v'] for w in full) / len(full)
            if part: avg = avg + sum(w['v'] * w['n'] for w in part) / len(part) / most * len(part) ** gain   # gain 0: hybrid; 1: same total as add
        elif rule == 'rescale':   # stretch every shorter update to the busiest device's length, then average them equally
            full = [w for w in W if w['n'] == most]; L = np.mean([np.linalg.norm(w['v']) for w in full])
            avg = sum(w['v'] * (L / (np.linalg.norm(w['v']) + 1e-12) if w['n'] < most else 1.0) for w in W) / len(W)
        else: avg = acc / most if rule == 'add' else acc / np.maximum(weight, 1)
        if mom: vel = mom * vel + avg; avg = avg + mom * vel
        want = avg + err_down; got = wire.decode(wire.encode(want, 'int8', sizes), 'int8', sizes); err_down = want - got; base = base + got
        if (r + 1) * H in snaps: out[(r + 1) * H] = base.copy()
    out[rounds * H] = base; return out

_val = None
def score(v, size='small'):
    global _val
    m, T, _ = common.build(size, 0); m.eval(); common.load(m, v)
    if _val is None: _val = common.data('val')
    n = (len(_val) - 1) // T; s = 0.0
    with torch.no_grad():
        for i in range(0, n, 64): ix = np.arange(i, min(i + 64, n)) * T; x, y = common.windows(_val, ix, T); s += m(x, y)[1].item() * len(ix)
    return s / n

def S(n=H, heads=0, top=0, batch=0): return dict(steps=n, heads=heads, top=top, batch=batch)
STRONG, WEAK = S(), S(12)                                  # a weak device: about a quarter of the strong one's speed (like the M31 against a laptop)
def arm(devs, rule='add', mom=0.0, steps=2000, gain=0.0, size='small', lr=4e-3, check=False):
    a = dict(devices=devs, rule=rule, mom=mom, steps=steps, gain=gain, size=size, lr=lr)
    if check: a['check'] = True   # only stored when on, so older result files keep matching
    return a
SETS = {
  # how much is a weak device worth? "one, N steps" gives the curve to read off how many strong steps each setup is worth
  'many': {**{f'one, {s} steps': arm([STRONG], steps=s) for s in (2000, 2500, 3000)},
           **{f'strong + {n} weak, add': arm([STRONG] + [WEAK] * n) for n in (1, 2, 4, 8)},
           **{f'strong + {n} weak, average': arm([STRONG] + [WEAK] * n, 'average') for n in (4, 8)},
           'two strong, add': arm([STRONG, STRONG]), '8 weak only': arm([WEAK] * 8)},
  'check': {'+ weak, whole AI, add': arm([STRONG, WEAK])},   # against the real network's 1.7626 / 1.7650 (seeds 7, 8)
}

def job(a):
    name, spec, seed, out = a; f = os.path.join(out, f'{name.replace(", ", "_").replace(" ", "-").replace("/", "-of-")}-s{seed}.json')
    if os.path.exists(f): return json.load(open(f))
    torch.set_num_threads(1); t = time.time(); snaps = tuple(range(spec['steps'] // 10, spec['steps'] + 1, spec['steps'] // 10))
    res = simulate(spec['devices'], seed, spec['steps'], spec['rule'], spec['mom'], snaps=snaps, gain=spec.get('gain', 0.0), size=spec.get('size', 'small'), lr=spec.get('lr', 4e-3), check=spec.get('check', False))
    r = dict(arm=name, seed=seed, **{k: v for k, v in spec.items()}, loss={s: round(score(v, spec.get('size', 'small')), 4) for s, v in res.items()}, seconds=round(time.time() - t))
    json.dump(r, open(f, 'w')); print(f'{time.strftime("%H:%M:%S")} {name} seed {seed}: {r["loss"][spec["steps"]]} ({r["seconds"]} s)', flush=True); return r

SETS['core2'] = {**{f'strong + {n} weak, average': arm([STRONG] + [WEAK] * n, 'average') for n in (8, 4)},
                 **{f'strong + {n} weak, hybrid': arm([STRONG] + [WEAK] * n, 'hybrid') for n in (8, 4)},
                 'one, 3000 steps': SETS['many']['one, 3000 steps'], 'strong + 2 weak, average': arm([STRONG] + [WEAK] * 2, 'average'),
                 **{k: v for k, v in SETS['many'].items() if k in ('strong + 2 weak, add', 'one, 2500 steps', 'strong + 1 weak, add', 'one, 2000 steps', '8 weak only')}}
SETS['tune-gain'] = {**{f'strong + {n} weak, hybrid, gain {g}': arm([STRONG] + [WEAK] * n, 'hybrid', gain=g) for n in (8, 4) for g in (0.5,)},
                     'strong + 8 weak, hybrid': arm([STRONG] + [WEAK] * 8, 'hybrid'), 'one, 2000 steps': arm([STRONG])}
SETS['more-seeds'] = {'strong + 4 weak, hybrid': SETS['core2']['strong + 4 weak, hybrid'], 'one, 2000 steps': arm([STRONG])}
SETS['small-batch'] = {f'strong + {n} weak, small batch, average': arm([STRONG] + [S(batch=3)] * n, 'average') for n in (1, 4, 8)}
SETS['gain-confirm'] = {'strong + 4 weak, hybrid, gain 0.5': SETS['tune-gain']['strong + 4 weak, hybrid, gain 0.5']}
SETS['speed'] = {**{f'strong + 1 weak at {n}/50, {r}': arm([STRONG, S(n)], r) for n in (25, 37) for r in ('add', 'average')},
                 'two strong, average': arm([STRONG, STRONG], 'average'), 'strong + 1 weak, average': arm([STRONG, WEAK], 'average')}
SETS['add2-seeds'] = {'strong + 2 weak, add': SETS['many']['strong + 2 weak, add']}
SETS['rescale'] = {f'strong + {n} weak, rescale': arm([STRONG] + [WEAK] * n, 'rescale') for n in (4, 1)}
SETS['momentum'] = {f'strong + 4 weak, {r}, momentum 0.7': arm([STRONG] + [WEAK] * 4, r, mom=0.7) for r in ('hybrid', 'average')}
SETS['mom-confirm'] = {'strong + 4 weak, average, momentum 0.7': SETS['momentum']['strong + 4 weak, average, momentum 0.7'], 'strong + 8 weak, average, momentum 0.7': arm([STRONG] + [WEAK] * 8, 'average', mom=0.7), 'one, 2000 steps, momentum 0.7': arm([STRONG], 'average', mom=0.7)}
SETS['medium'] = {'medium: one, 2000 steps': arm([STRONG], 'average', size='medium'), 'medium: strong + 4 weak, average': arm([STRONG] + [WEAK] * 4, 'average', size='medium'),
                  'medium: strong + 4 weak, hybrid': arm([STRONG] + [WEAK] * 4, 'hybrid', size='medium')}
for _k, _a in list(SETS['medium'].items()): SETS['medium-' + _a['rule'] + ('-one' if len(_a['devices']) == 1 else '')] = {_k: _a}
SETS['mom4'] = {'strong + 4 weak, average, momentum 0.7': SETS['momentum']['strong + 4 weak, average, momentum 0.7']}
SETS['mom12'] = {f'strong + {n} weak, average, momentum 0.7': arm([STRONG] + [WEAK] * n, 'average', mom=0.7) for n in (2, 1)}
SETS['medium-lr'] = {'medium: one, 2000 steps, lr 2e-3': arm([STRONG], 'average', size='medium', lr=2e-3)}
for _r in ('average', 'hybrid'): SETS['medium-lr-' + _r] = {f'medium: strong + 4 weak, {_r}, lr 2e-3': arm([STRONG] + [WEAK] * 4, _r, size='medium', lr=2e-3)}
SETS['mom-sweep'] = {f'strong + 4 weak, average, momentum {m}': arm([STRONG] + [WEAK] * 4, 'average', mom=m) for m in (0.5, 0.7, 0.9)}   # one momentum value was the paper's main gap
SETS['medium-confirm'] = {'medium: one, 2000 steps, lr 2e-3': arm([STRONG], 'average', size='medium', lr=2e-3),
  **{f'medium: strong + 4 weak, {r}, lr 2e-3': arm([STRONG] + [WEAK] * 4, r, size='medium', lr=2e-3) for r in ('average', 'hybrid')},
  'medium: strong + 4 weak, average, momentum 0.7, lr 2e-3': arm([STRONG] + [WEAK] * 4, 'average', mom=0.7, size='medium', lr=2e-3)}   # does the main result hold at 4x size?
W2, W4 = dict(WEAK, lrx=2.0), dict(WEAK, lrx=4.0)
SETS['lr-scale'] = {'strong + 4 weak, average, weak lr x2': arm([STRONG] + [W2] * 4, 'average'),   # Basit et al. 2026 scale each group's learning rate;
                    'strong + 4 weak, average, weak lr x4': arm([STRONG] + [W4] * 4, 'average')}   # here: longer steps on the weak devices
SETS['base'] = {'one, 2000 steps': SETS['many']['one, 2000 steps'], 'strong + 4 weak, average': SETS['many']['strong + 4 weak, average']}   # same-machine baselines
BADN, BADF = dict(WEAK, bad='noise'), dict(WEAK, bad='flip')
SETS['bad-device'] = {'strong + 4 weak, average, check': arm([STRONG] + [WEAK] * 4, 'average', check=True),   # does the check cost anything when all are honest?
    **{f'strong + 3 weak + 1 {k}, average{c}': arm([STRONG] + [WEAK] * 3 + [b], 'average', check=bool(c)) for k, b in (('broken', BADN), ('cheat', BADF)) for c in ('', ', check')}}
SETS['core'] = {k: v for k, v in SETS['many'].items() if 'average' not in k and k != 'two strong, add'}   # the trimmed set (Mac too slow for all)
SETS['curve'] = {f'one, {s} steps': arm([STRONG], steps=s) for s in (1000, 1500)}   # extends the 'many' curve downwards

def report(folder):
    """Reads every result in a folder. 'Worth' = how many steps the strong device alone would need for the same score, read off the
    'one, N steps' runs (straight line through score against log steps, per seed). 'Counted' = the extra steps as a share of the weak devices' steps."""
    R = [json.load(open(os.path.join(folder, f))) for f in sorted(os.listdir(folder)) if f.endswith('.json')]
    fin = lambda r: r['loss'][str(r['steps'])]
    curve = {}
    for r in R:
        if r['arm'].startswith('one, ') and r['arm'].endswith(' steps'): curve.setdefault(r['seed'], []).append((np.log(r['steps']), fin(r)))
    rows = []; extrap = set()
    for name in dict.fromkeys(r['arm'] for r in R):
        G = sorted((r for r in R if r['arm'] == name), key=lambda r: r['seed']); worth, counted = [], []
        for r in G:
            c = sorted(curve.get(r['seed'], []))
            if len(c) >= 2:
                xs = [x for x, _ in c]; ys = [y for _, y in c]; v = fin(r)          # interpolate between the two neighbouring 'one' runs
                j = next((j for j in range(len(c) - 1) if ys[j + 1] <= v <= ys[j]), 0 if v > ys[0] else len(c) - 2)
                if not ys[j + 1] <= v <= ys[j]: extrap.add(name)
                s = float(np.exp(xs[j] + (v - ys[j]) / (ys[j + 1] - ys[j]) * (xs[j + 1] - xs[j]))); worth.append(s)
                strong = sum(d['steps'] for d in r['devices'] if d['steps'] >= H) * r['steps'] // H; weak = sum(d['steps'] for d in r['devices'] if d['steps'] < H) * r['steps'] // H
                if weak and not name.startswith('one'): counted.append((s - strong) / weak)
        f = [fin(r) for r in G]
        rows.append((name, f, st.mean(f), st.mean(worth) if worth else None, st.mean(counted) if counted else None))
    print(f'{"setup":30} {"score, each seed":24} {"mean":>7} {"worth (steps)":>14} {"weak work counted":>18}')
    if extrap: print('* worth extrapolated beyond the measured range for:', ', '.join(sorted(extrap)))
    for n, f, m, w, c in rows: print(f'{n:30} {" ".join(f"{x:.4f}" for x in f):24} {m:7.4f} {"" if w is None else f"{w:14.0f}"} {"" if c is None else f"{c:17.0%}"}')
    return rows

if __name__ == '__main__' and sys.argv[1] == 'report': report(sys.argv[2])

if __name__ == '__main__' and sys.argv[1] != 'report':
    arms = SETS[sys.argv[1]]; out = os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True); seeds = [int(s) for s in sys.argv[3].split(',')]; jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    todo = [(n, a, s, out) for s in seeds for n, a in arms.items()]
    if sys.argv[1] != 'core2': todo.sort(key=lambda j: -sum(d['steps'] for d in j[1]['devices']) * j[1]['steps'])   # longest first
    if jobs == 1: res = [job(j) for j in todo]
    else:
        with ProcessPoolExecutor(jobs) as ex: res = list(ex.map(job, todo))
    print(f'\n{"setup":30} {"final score, each seed":30} {"mean":>7}')
    for n in arms:
        f = [r['loss'][str(r['steps'])] if str(r['steps']) in r['loss'] else r['loss'][r['steps']] for r in sorted((r for r in res if r['arm'] == n), key=lambda r: r['seed'])]
        print(f'{n:30} {" ".join(f"{x:.4f}" for x in f):30} {st.mean(f):7.4f}')
