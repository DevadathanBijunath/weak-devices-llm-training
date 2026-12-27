"""One trainer against two, on one computer. Runs one setup at a time, then scores every saved model on the whole held-out text.
Usage: python compare.py <output folder> [seeds] [steps] [base|tune|confirm] [runs at once]"""
import json, os, statistics as st, subprocess, sys, time
import numpy as np, torch, common
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.abspath(sys.argv[1]); SEEDS = (sys.argv[2] if len(sys.argv) > 2 else '1337,1338,1339').split(','); STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
ARMS = {  # trainers, steps each, share every, format, mode
    'one': (1, STEPS, 50, 'f32', 'local'), 'one, double steps': (1, 2 * STEPS, 50, 'f32', 'local'),
    'two, every step': (2, STEPS, 1, 'f32', 'every-step'), 'two, every 50': (2, STEPS, 50, 'f32', 'local'),
    'two, every 50, 8-bit': (2, STEPS, 50, 'int8', 'local'), 'two, every 200, 8-bit': (2, STEPS, 200, 'int8', 'local')}
def two(olr, mu, n=2, H=50, lr=1e-3): return (n, STEPS, H, 'int8', 'local', olr, mu, lr)
def one(lr): return (1, STEPS, 50, 'f32', 'local', 1, 0, lr)
def every(lr): return (2, STEPS, 1, 'f32', 'every-step', 1, 0, lr)
SETS = {'base': ARMS, 'tune': {'one': ARMS['one'], 'two, plain': two(1, 0), 'two, x1.5': two(1.5, 0), 'two, x2': two(2, 0), 'two, momentum 0.5': two(1, .5), 'two, momentum 0.7': two(1, .7),
    'two, DiLoCo 0.7 0.9': two(.7, .9), 'one, x2': two(2, 0, 1), 'one, momentum 0.5': two(1, .5, 1), 'one, momentum 0.7': two(1, .7, 1), 'one, DiLoCo 0.7 0.9': two(.7, .9, 1)},
  'rates': {'one': one(1e-3), 'one, lr 2e-3': one(2e-3), 'one, lr 4e-3': one(4e-3), 'one, lr 8e-3': one(8e-3), 'one, mom 0.7, lr 2e-3': two(1, .7, 1, lr=2e-3), 'one, mom 0.7, lr 4e-3': two(1, .7, 1, lr=4e-3),
    'two, mom 0.7, lr 2e-3': two(1, .7, lr=2e-3), 'two, mom 0.7, lr 4e-3': two(1, .7, lr=4e-3), 'two, plain, lr 2e-3': two(1, 0, lr=2e-3), 'two, plain, lr 4e-3': two(1, 0, lr=4e-3), 'two, every step, lr 2e-3': every(2e-3), 'two, every step, lr 4e-3': every(4e-3)},
  'confirm': {'one': one(4e-3), 'one, double steps': (1, 2 * STEPS, 50, 'f32', 'local', 1, 0, 4e-3), 'two, every step': every(4e-3), 'two, every 50, plain': two(1, 0, lr=4e-3),
    'two, every 50, momentum': two(1, .7, lr=4e-3), 'two, every 200, momentum': two(1, .7, H=200, lr=4e-3)}}
W, HALF, QUARTER, TOP = ['--steps', '12'], ['--heads', '2', '--steps', '26'], ['--heads', '1', '--steps', '50'], ['--top', '1', '--steps', '23']   # each about 12 full steps of work
def helped(*weak): return (*two(1, .7, n=1 + len(weak), lr=4e-3), [[], *weak])
SETS['slices'] = {'one': one(4e-3), '+ weak, whole AI': helped(W), '+ weak, half slice': helped(HALF), '+ weak, quarter slice': helped(QUARTER), '+ weak, last layer': helped(TOP)}
SETS['rules'] = {'one': one(4e-3), 'one, momentum': two(1, .7, n=1, lr=4e-3), **{f'{n}, {r}': (2, STEPS, 50, 'int8', 'local', 1, 0, 4e-3, [[], w], r) for n, w in (('+ weak, whole AI', W), ('+ weak, half slice', HALF)) for r in ('average', 'add')}}
ARMS = SETS[sys.argv[4] if len(sys.argv) > 4 else 'base']; JOBS = int(sys.argv[5]) if len(sys.argv) > 5 else 1
EVERY = max(1, STEPS // (20 if ARMS is SETS['confirm'] else 10))

def run(arm, seed):
    n, steps, H, fmt, mode, olr, mu, lr, extra, rule = (*ARMS[arm], *(1.0, 0.0, 1e-3, None, 'average')[len(ARMS[arm]) - 5:]); out = f'{OUT}/{arm.replace(", ", "_").replace(" ", "-")}-s{seed}'
    if os.path.exists(out + '/result.json'): return out
    py = [sys.executable]; c = subprocess.Popen(py + [f'{HERE}/coordinator.py', '--out', out, '--trainers', str(n), '--seed', seed, '--rounds', str(steps // H), '--local-steps', str(H), '--fmt', fmt, '--mode', mode, '--snap', str(max(1, EVERY // H)), '--timeout', '600', '--outer-lr', str(olr), '--outer-momentum', str(mu), '--lr', str(lr), '--combine', rule])
    while not (os.path.exists(out + '/port') and open(out + '/port').read()): assert c.poll() is None; time.sleep(0.05)
    ts = [subprocess.Popen(py + [f'{HERE}/trainer.py', '--port', open(out + '/port').read(), '--name', f't{i}', *(extra[i] if extra else [])]) for i in range(n)]
    assert [p.wait() for p in (c, *ts)] == [0] * (n + 1), 'a program failed'
    log = [json.loads(l) for l in open(out + '/log.jsonl')]; t0 = next(l['t'] for l in log if l['event'] == 'start'); r = [l for l in log if l['event'] == 'round']; end = log[-1]; assert end['event'] == 'finished'
    assert all(len(x['trainers']) == n for x in r), 'a trainer missed a round'
    json.dump({'arm': arm, 'seed': seed, 'seconds': r[-1]['t'] - t0, 'MB_up_per_trainer': end['up'] / n / 1e6, 'MB_down_per_trainer': end['down'] / n / 1e6, 'snap_t': {l['step']: l['t'] - t0 for l in log if l['event'] == 'snapshot'}}, open(out + '/result.json', 'w')); return out

def score(m, T, v, val):
    common.load(m, v); n = (len(val) - 1) // T; s = 0.0
    with torch.no_grad():
        for i in range(0, n, 64):
            ix = np.arange(i, min(i + 64, n)) * T; x, y = common.windows(val, ix, T); s += m(x, y)[1].item() * len(ix)
    return s / n

torch.set_num_threads(2)
from concurrent.futures import ThreadPoolExecutor
def timed(job): t = time.time(); d = run(*job); print(f'{time.strftime("%H:%M:%S")} seed {job[1]} {job[0]}: {time.time() - t:.0f} s', flush=True); return d
with ThreadPoolExecutor(JOBS) as ex: dirs = list(ex.map(timed, [(arm, seed) for seed in SEEDS for arm in ARMS]))   # JOBS > 1: ignore the seconds column
m, T, _ = common.build('small', 0); m.eval(); val = common.data('val'); res = []
for d in dirs:
    r = json.load(open(d + '/result.json'))
    if 'loss' not in r:
        r['loss'] = {str(int(f[6:12])): round(score(m, T, np.load(f'{d}/{f}'), val), 4) for f in sorted(os.listdir(d)) if f.endswith('.npy')}; json.dump(r, open(d + '/result.json', 'w'))
        for f in sorted(os.listdir(d))[:]:
            if f.endswith('.npy') and int(f[6:12]) != max(map(int, r['loss'])): os.remove(f'{d}/{f}')
    res.append(r)
print(f'\n{"setup":24} {"final loss, each seed":26} {"mean":>6} {"steps to match one":>22} {"seconds":>8} {"MB up":>7} {"MB down":>7}')
goal = {r['seed']: r['loss'][str(STEPS)] for r in res if r['arm'] == 'one'}
for arm in ARMS:
    R = [r for r in res if r['arm'] == arm]; f = [r['loss'][max(r['loss'], key=int)] for r in R]
    hit = [next((s for s, l in sorted(((int(a), b) for a, b in r['loss'].items())) if l <= goal[r['seed']]), '-') for r in R]
    print(f'{arm:24} {" ".join(f"{x:.4f}" for x in f):26} {st.mean(f):6.4f} {" ".join(map(str, hit)):>22} {st.mean(r["seconds"] for r in R):8.0f} {st.mean(r["MB_up_per_trainer"] for r in R):7.1f} {st.mean(r["MB_down_per_trainer"] for r in R):7.1f}')
