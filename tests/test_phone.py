"""The phone trainer must do the same training as PyTorch. Usage: python tests/test_phone.py <command that runs phone_trainer, port goes at the end>"""
import json, os, secrets, socket, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import subprocess, numpy as np, torch, common, wire
def check(cmd, ixfile, size, heads, fmt, rounds=3, H=4):
    m, T, B = common.build(size, 3, heads); sizes = common.sizes_of(m); base = common.flat(m); opt = common.optimizer(m); d = common.data('train'); ix = np.fromfile(ixfile, '<i4'); at = 0; err = np.zeros_like(base); worst = 0; lr = 4e-3
    srv = socket.create_server(('127.0.0.1', PORT)); p = subprocess.Popen([*cmd, '--heads', str(heads), '--steps', str(H)], stdout=subprocess.DEVNULL); srv.settimeout(30); s, _ = srv.accept(); s.settimeout(120)
    nonce = secrets.token_hex(16); wire.send(s, {'nonce': nonce}); h, _ = wire.recv(s); assert h['proof'] == wire.proof('', nonce) and h['heads'] == heads
    wire.send(s, {'kind': 'model', 'done': False, 'round': 0, 'id': 0, 'size': size, 'seed': 3, 'mode': 'local', 'fmt': fmt, 'local_steps': H, 'total_steps': 200, 'lr': lr}, base.astype('<f4').tobytes())
    for r in range(rounds):
        common.load(m, base); losses = []
        for i in range(H):
            x, y = common.windows(d, ix[at:at + B], T); at += B; loss = m(x, y)[1]; opt.zero_grad(set_to_none=True); loss.backward(); losses.append(loss.item())
            for q in opt.param_groups: q['lr'] = common.lr_at(r * H + i, 200, lr)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        want = common.flat(m) - base; h, body = wire.recv(s); got = wire.decode(body, fmt, sizes); assert h['round'] == r and h['steps'] == H
        assert abs(h['loss'] - np.mean(losses)) < 2e-3, (h['loss'], np.mean(losses)); gap = np.linalg.norm(got - want) / np.linalg.norm(want); worst = max(worst, gap)
        down = wire.encode(got, fmt, sizes); base = base + wire.decode(down, fmt, sizes); wire.send(s, {'kind': 'combined', 'round': r + 1, 'done': r == rounds - 1}, down)
    assert p.wait(30) == 0; srv.close(); print(f'PASS {size}, {heads} heads, {fmt}: updates differ from PyTorch by {worst:.2%}'); assert worst < (0.03 if fmt == 'f32' else 0.06)
PORT = int(sys.argv[1]); IX = sys.argv[2]
if not os.path.exists(IX): np.random.default_rng(1).integers(0, 1003854 - 257, 4000).astype('<i4').tofile(IX)
if len(sys.argv) > 3:
    for a in (('tiny', 2, 'f32'), ('small', 1, 'f32'), ('small', 2, 'int8')): check(sys.argv[3:], IX, *a)
