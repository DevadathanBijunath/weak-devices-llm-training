import contextlib, io, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from model import GPT, GPTConfig

SIZES = {  # layers, heads, width, context, batch
    'tiny': (2, 2, 32, 32, 8), 'small': (4, 4, 128, 64, 12), 'medium': (4, 4, 256, 64, 12), 'full': (6, 6, 384, 256, 64)}

def build(size, seed, heads=None):
    """heads: keep only this many attention heads, which gives a narrower model (a slice)."""
    L, H, C, T, B = SIZES[size]; torch.manual_seed(seed)
    if heads: C = C // H * heads; H = heads
    with contextlib.redirect_stdout(io.StringIO()):
        m = GPT(GPTConfig(block_size=T, vocab_size=65, n_layer=L, n_head=H, n_embd=C, dropout=0.0, bias=False))
    return m, T, B

def sizes_of(m): return [p.numel() for p in m.parameters()]
def slice_index(size, heads=None, top=0):
    """Where a slice's numbers sit inside the whole AI. Returns (numbers it holds, numbers it trains), as one list of positions per tensor.
    heads: keep the first few attention heads (narrower model). top: train only the last few layers, but hold all of them."""
    L, H, C, _, _ = SIZES[size]; h = heads or H; c = C // H * h; full, _, _ = build(size, 0); hold, train, at = [], [], 0
    with torch.device('meta'): small, _, _ = build(size, 0, h)
    for (name, p), q in zip(full.named_parameters(), small.parameters()):
        a = np.arange(at, at + p.numel()).reshape(p.shape); at += p.numel()
        if name.endswith('c_attn.weight'): a = np.concatenate([a[k * C:k * C + c, :c] for k in range(3)])     # query, key and value are stacked
        else: a = a[tuple(slice(n) for n in q.shape)]
        assert a.shape == tuple(q.shape); a = a.reshape(-1); hold.append(a); parts = name.split('.')
        if not top or parts[1] == 'ln_f' or (parts[1] == 'h' and int(parts[2]) >= L - top): train.append(a)
    return hold, train

def flat(m, trained_only=False): return torch.cat([p.detach().reshape(-1) for p in m.parameters() if p.requires_grad or not trained_only]).numpy().copy()

def load(m, v):
    i = 0; t = torch.from_numpy(v)
    with torch.no_grad():
        for p in m.parameters(): n = p.numel(); p.copy_(t[i:i + n].view_as(p)); i += n

def data(split): return np.fromfile(os.path.join(HERE, 'data', split + '.bin'), dtype=np.uint16).astype(np.int64)

def windows(d, ix, T):
    x = np.stack([d[i:i + T] for i in ix]); y = np.stack([d[i + 1:i + 1 + T] for i in ix])
    return torch.from_numpy(x), torch.from_numpy(y)

def lr_at(step, total, lr=1e-3, warm=100):
    min_lr = lr / 10
    if step < warm: return lr * (step + 1) / (warm + 1)
    r = min(1.0, (step - warm) / max(1, total - warm))
    return min_lr + 0.5 * (1 + np.cos(np.pi * r)) * (lr - min_lr)

def optimizer(m):
    with contextlib.redirect_stdout(io.StringIO()): return m.configure_optimizers(0.1, 1e-3, (0.9, 0.99), 'cpu')
