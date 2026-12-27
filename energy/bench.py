"""Times the two jobs a device can do, for the energy measurement: training steps of the 0.8M model and forward passes of the 10.7M teacher
(batch 12 x 64). Run by bench.ps1, which reads the energy counters around each part. Prints one line per part.
Usage: python bench.py <seconds per part> <threads> <teacher.pt>"""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, torch, common, teach
secs, threads = float(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(threads)
m, T, B = common.build('small', 1); opt = common.optimizer(m); d = common.data('train'); rng = np.random.default_rng(1); t = teach.load_teacher(sys.argv[3])
def batch(): return common.windows(d, rng.integers(0, len(d) - T - 1, B), T)
def train():
    x, y = batch(); loss = m(x, y)[1]; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
def label():
    x, _ = batch()
    with torch.no_grad(): teach.teacher_logits(t, x).softmax(-1).topk(8, -1)
for name, f in (('train', train), ('teach', label)):
    for _ in range(3): f()                                           # warm up
    print(f'START {name} {time.time():.3f}', flush=True); n = 0; a = time.time()
    while time.time() - a < secs: f(); n += 1
    print(f'END {name} {time.time():.3f} {n}', flush=True)
