"""Experiments with many pretend devices on one computer. Every device is the C trainer (phone/phone_trainer.c, checked against PyTorch),
which needs little memory, so many can run at once. Scores every saved model on the whole held-out text afterwards.
Usage: python experiments.py <set> <output folder> <seeds> [runs at once]"""
import json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, common
HERE = os.path.dirname(os.path.abspath(__file__)); BIN = os.path.join(HERE, 'phone', 'bin', 'mac_trainer'); STEPS, H = 2000, 50

def arm(devices, rule='average', mom=0.0, lr=4e-3, H=H): return dict(devices=devices, rule=rule, mom=mom, lr=lr, H=H)
STRONG = []                                  # whole AI, every step of the round
def weak(steps=12, heads=0): return ['--steps', str(steps)] + (['--heads', str(heads)] if heads else [])
SETS = {
  'many': {'one strong': arm([STRONG]), 'two strong, average, momentum': arm([STRONG, STRONG], mom=.7),
           **{f'strong + {n} weak, {r}': arm([STRONG] + [weak()] * n, r) for n in (1, 2, 4, 8) for r in ('add', 'average')}},
  'many-slices': {f'strong + {n} weak half slices, add': arm([STRONG] + [weak(26, 2)] * n, 'add') for n in (2, 4, 8)},
  'smoke': {'one strong': arm([STRONG]), 'strong + 2 weak, add': arm([STRONG, weak(), weak()], 'add')},
}

def run(name, a, seed, out_root, steps=STEPS):
    out = os.path.join(out_root, name.replace(', ', '_').replace(' ', '-') + f'-s{seed}')
    if os.path.exists(out + '/result.json'): return out
    os.makedirs(out, exist_ok=True)
    c = subprocess.Popen([sys.executable, f'{HERE}/coordinator.py', '--out', out, '--trainers', str(len(a['devices'])), '--seed', str(seed), '--rounds', str(steps // a['H']),
        '--local-steps', str(a['H']), '--fmt', 'int8', '--snap', str(max(1, 200 // a['H'])), '--timeout', '900', '--idle', '300', '--lr', str(a['lr']),
        '--combine', a['rule'], '--outer-momentum', str(a['mom'])], stdout=subprocess.DEVNULL)
    while not (os.path.exists(out + '/port') and open(out + '/port').read()): assert c.poll() is None, 'coordinator failed'; time.sleep(0.05)
    port = open(out + '/port').read()
    ts = [subprocess.Popen([BIN, '--port', port, '--data', f'{HERE}/data/train.bin', '--threads', '1', *d], stdout=open(f'{out}/device{i}.txt', 'w')) for i, d in enumerate(a['devices'])]
    assert [p.wait() for p in (c, *ts)] == [0] * (len(ts) + 1), 'a program failed'
    log = [json.loads(l) for l in open(out + '/log.jsonl')]; t0 = next(l['t'] for l in log if l['event'] == 'start'); r = [l for l in log if l['event'] == 'round']; end = log[-1]
    assert end['event'] == 'finished' and all(len(x['trainers']) == len(ts) for x in r), 'a device missed a round'
    json.dump({'arm': name, 'seed': seed, 'seconds': end['seconds'], 'MB_up': end['up'] / 1e6, 'MB_down': end['down'] / 1e6, **{k: v for k, v in a.items() if k != 'devices'}, 'devices': a['devices']}, open(out + '/result.json', 'w'))
    return out

def score_all(dirs):
    torch.set_num_threads(2); m, T, _ = common.build('small', 0); m.eval(); val = common.data('val'); n = (len(val) - 1) // T; res = []
    for d in dirs:
        r = json.load(open(d + '/result.json'))
        if 'loss' not in r:
            r['loss'] = {}
            for f in sorted(x for x in os.listdir(d) if x.endswith('.npy')):
                common.load(m, np.load(f'{d}/{f}')); s = 0.0
                with torch.no_grad():
                    for i in range(0, n, 64): ix = np.arange(i, min(i + 64, n)) * T; x, y = common.windows(val, ix, T); s += m(x, y)[1].item() * len(ix)
                r['loss'][str(int(f[6:12]))] = round(s / n, 4)
            json.dump(r, open(d + '/result.json', 'w'))
            for f in os.listdir(d):
                if f.endswith('.npy'): os.remove(f'{d}/{f}')
        res.append(r)
    return res

def table(res, names):
    print(f'\n{"setup":42} {"final score, each seed":24} {"mean":>6} {"MB up per device":>17}')
    for a in names:
        R = sorted((r for r in res if r['arm'] == a), key=lambda r: r['seed']); f = [r['loss'][str(STEPS)] for r in R]
        print(f'{a:42} {" ".join(f"{x:.4f}" for x in f):24} {st.mean(f):6.4f} {st.mean(r["MB_up"] / len(r["devices"]) for r in R):17.1f}')

if __name__ == '__main__':
    S = SETS[sys.argv[1]]; out = os.path.abspath(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(',')]; jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    if sys.argv[1] == 'smoke': STEPS = 200
    def go(job): t = time.time(); d = run(*job, out, STEPS); print(f'{time.strftime("%H:%M:%S")} {job[0]} seed {job[2]}: {time.time() - t:.0f} s', flush=True); return d
    with ThreadPoolExecutor(jobs) as ex: dirs = list(ex.map(go, [(n, a, s) for s in seeds for n, a in S.items()]))
    table(score_all(dirs), list(S))
