"""One device: gets the shared AI, trains it on its own text, and sends back what changed. Reconnects if the link drops."""
import argparse, socket, time
import numpy as np, torch
import common, wire
from coordinator import common_step

def session(a, state):
    s = socket.create_connection((a.host, a.port), timeout=20); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    h, _ = wire.recv(s, 0); wire.send(s, {'name': a.name, 'proof': wire.proof(wire.token(), h['nonce']), 'heads': a.heads, 'top': a.top}); s.settimeout(None)
    h, body = wire.recv(s)
    if h['done']: return
    cfg = h; m, T, B = common.build(cfg['size'], cfg['seed'], a.heads or None); d = common.data('train'); n = min(a.steps or cfg['local_steps'], cfg['local_steps'])
    if a.top:                                          # train only the last layers; the rest stay fixed on this device
        keep = {id(p) for b in [*m.transformer.h[len(m.transformer.h) - a.top:], m.transformer.ln_f] for p in b.parameters()}
        for p in m.parameters(): p.requires_grad_(id(p) in keep)
    sizes = common.sizes_of(m); up_sizes = [p.numel() for p in m.parameters() if p.requires_grad]
    if 'opt' not in state: state.update(m=m, opt=common.optimizer(m), err=np.zeros(sum(up_sizes), np.float32), rng=np.random.default_rng([cfg['seed'], cfg['id']]))
    m, opt, err = state['m'], state['opt'], state['err']
    while True:
        if h['kind'] == 'model':
            if h['done']: return
            base = wire.decode(body, 'f32', sizes); common.load(m, base); cfg = h
        elif cfg['mode'] == 'local': base = base + wire.decode(body, cfg['fmt'], sizes); common.load(m, base)
        else: common_step(m, opt, wire.decode(body, 'f32', sizes), h['round'] - 1, cfg['total_steps'], cfg['lr'])
        if h['done']: return
        r = h['round']; loss_sum = 0.0; before = common.flat(m, True)
        for i in range(n):
            step = r * cfg['local_steps'] + i * cfg['local_steps'] // n
            if cfg['mode'] == 'every-step':            # trainers take different parts of one big shared batch
                ix = np.random.default_rng([cfg['seed'], step]).integers(0, len(d) - T - 1, B * cfg['world'])[cfg['rank'] * B:(cfg['rank'] + 1) * B]
            else: ix = state['rng'].integers(0, len(d) - T - 1, B)
            x, y = common.windows(d, ix, T); loss = m(x, y)[1]; opt.zero_grad(set_to_none=True); loss.backward(); loss_sum += loss.item()
            if cfg['mode'] == 'local':
                for q in opt.param_groups: q['lr'] = common.lr_at(step, cfg['total_steps'], cfg['lr'])
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0); opt.step()
            if a.slow: time.sleep(a.slow)
        if cfg['mode'] == 'local':
            want = common.flat(m, True) - before + err; out = wire.encode(want, cfg['fmt'], up_sizes); err[:] = want - wire.decode(out, cfg['fmt'], up_sizes)
        else: out = wire.encode(torch.cat([p.grad.reshape(-1) for p in m.parameters()]).numpy(), 'f32', sizes)
        wire.send(s, {'round': r, 'steps': n, 'loss': loss_sum / n}, out); h, body = wire.recv(s)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--host', default='127.0.0.1'); p.add_argument('--port', type=int, required=True); p.add_argument('--name', default="trainer")
    p.add_argument('--heads', type=int, default=0, help='train a narrower slice with this many attention heads (0 = all)'); p.add_argument('--top', type=int, default=0, help='train only the last few layers (0 = all)')
    p.add_argument('--steps', type=int, default=0, help='steps per round for this device (0 = the coordinator\'s number)')
    p.add_argument('--threads', type=int, default=1); p.add_argument('--slow', type=float, default=0, help='extra seconds per step, to imitate a slow device'); p.add_argument('--retry', type=float, default=30)
    a = p.parse_args(); torch.set_num_threads(a.threads); state = {}; gave_up = time.time() + a.retry
    while True:
        t = time.time()
        try: return session(a, state)
        except OSError as e:
            if time.time() - t > 5: gave_up = time.time() + a.retry
            if time.time() > gave_up: raise SystemExit(f'could not reach the coordinator: {e}')
            time.sleep(0.5)
if __name__ == '__main__': main()
