"""Keeps the shared AI, hands it to trainers, and combines what they learn.
Works in rounds. Trainers may join, leave, or be too slow; the round goes on with whoever is left."""
import argparse, hmac, json, os, secrets, socket, threading, time
import numpy as np
import wire, common

class Round:
    def __init__(self, n): self.n = n; self.expected = set(); self.updates = {}; self.closed = threading.Event(); self.down = b''; self.first = None

class Coordinator:
    def __init__(self, a):
        self.a = a; m, _, _ = common.build(a.size, a.seed)
        self.base = common.flat(m); self.sizes = common.sizes_of(m); self.err = np.zeros_like(self.base); self.vel = np.zeros_like(self.base)
        self.cv = threading.Condition(); self.round = Round(0); self.waiting = set(); self.live = set(); self.next_id = 0; self.parts = {}
        self.up = self.downb = 0; self.finished = False; self.log_f = open(os.path.join(a.out, 'log.jsonl'), 'w'); self.t0 = None
    def log(self, **k):
        k = {'t': round(time.time(), 3), **k}; self.log_f.write(json.dumps(k) + '\n'); self.log_f.flush()
        if self.a.verbose: print(k, flush=True)

    def count(self, up=0, down=0):
        with self.cv: self.up += up; self.downb += down
    def send(self, s, header, body): self.count(down=wire.send(s, header, body))

    # ---- one thread per trainer ----
    def serve(self, s):
        cid = None
        try:
            s.settimeout(20); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            nonce = secrets.token_hex(16); wire.send(s, {'nonce': nonce}); h, _ = wire.recv(s, 0)
            if not hmac.compare_digest(str(h.get('proof')).encode(), wire.proof(wire.token(), nonce).encode()): self.log(event='refused'); return
            s.settimeout(None); s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            with self.cv: cid = self.next_id; self.next_id += 1; self.live.add(cid)
            self.log(event='joined', id=cid, name=str(h.get('name'))[:40])
            part = self.part(h)
            if part is None: self.log(event='refused', id=cid, why='bad slice'); return
            rnd = self.start_fresh(s, cid, part)
            while rnd:
                h, body = wire.recv(s, len(self.base) * 4 + 4096); self.count(up=len(body))
                if h.get('round') != rnd.n or rnd.closed.is_set():
                    self.log(event='late_update_dropped', id=cid, round=h.get('round')); rnd = self.start_fresh(s, cid, part); continue
                try:
                    v = wire.decode(body, self.a.fmt, part['up_sizes']); steps = h['steps']
                    if type(steps) is not int or not 1 <= steps <= self.a.local_steps: raise ValueError('bad step count')
                except (ValueError, KeyError) as e: self.log(event='bad_update', id=cid, why=str(e)); return
                with self.cv:
                    if not rnd.closed.is_set():
                        rnd.updates[cid] = (steps, v, h.get('loss'), part['up']); rnd.first = rnd.first or time.time(); self.cv.notify_all()
                rnd.closed.wait()
                if cid not in rnd.updates: rnd = self.start_fresh(s, cid, part); continue
                with self.cv: rnd2 = None if self.finished else self.round
                if rnd2 is not None and rnd2.n != rnd.n + 1: rnd = self.start_fresh(s, cid, part); continue   # fell behind
                self.send(s, {'kind': 'combined', 'round': rnd.n + 1, 'done': rnd2 is None}, rnd.down if part['whole'] else wire.cut(rnd.down, self.a.fmt, len(self.sizes), part['down'])); rnd = rnd2
        except OSError as e: self.log(event='connection_lost', id=cid, why=type(e).__name__)
        finally:
            with self.cv: self.live.discard(cid); self.waiting.discard(cid); self.round.expected.discard(cid); self.cv.notify_all()
            s.close()

    def part(self, h):
        """Which part of the AI this device holds and trains. None if it asks for something impossible."""
        L, H = common.SIZES[self.a.size][:2]; heads, top = h.get('heads') or H, h.get('top') or 0
        if type(heads) is not int or type(top) is not int or not 1 <= heads <= H or not 0 <= top <= L: return None
        if self.a.mode == 'every-step' and (heads, top) != (H, 0): return None
        with self.cv:
            if (heads, top) not in self.parts:
                hold, train = common.slice_index(self.a.size, heads, top)
                self.parts[heads, top] = {'whole': heads == H, 'down': np.concatenate(hold), 'up': np.concatenate(train), 'up_sizes': [len(t) for t in train]}
            return self.parts[heads, top]

    def start_fresh(self, s, cid, part):
        """Newcomers and late trainers get the whole current AI at the start of the next round."""
        with self.cv:
            self.waiting.add(cid); self.cv.notify_all()
            self.cv.wait_for(lambda: self.finished or cid in self.round.expected)
            if self.finished: rnd, body = None, b''
            else: rnd, body = self.round, self.base[part['down']].astype('<f4').tobytes(); rank = sorted(rnd.expected).index(cid); n = len(rnd.expected)
        if rnd is None: wire.send(s, {'kind': 'model', 'done': True}); return None
        a = self.a
        self.send(s, {'kind': 'model', 'done': False, 'round': rnd.n, 'rank': rank, 'world': n, 'id': cid, 'size': a.size, 'seed': a.seed,
            'mode': a.mode, 'fmt': a.fmt, 'local_steps': a.local_steps, 'total_steps': a.rounds * a.local_steps, 'lr': a.lr}, body)
        return rnd

    # ---- the rounds ----
    def run(self):
        a = self.a
        with self.cv:
            if not self.cv.wait_for(lambda: len(self.waiting) >= a.trainers, timeout=a.idle): raise SystemExit('not enough trainers joined')
            self.round.expected = set(self.waiting); self.waiting.clear(); self.t0 = time.time(); self.cv.notify_all()
        self.log(event='start', params=len(self.base), **{k: v for k, v in vars(a).items() if k != 'out'}); self.snap(0)
        while self.round.n < a.rounds:
            r = self.round
            with self.cv:
                idle_since = time.time()
                while not (r.updates and r.expected <= set(r.updates)):
                    if r.updates and time.time() - r.first > a.timeout: break       # do not wait for slow ones
                    if not r.expected and not r.updates and self.waiting:            # everyone left; newcomers take over
                        r.expected = set(self.waiting); self.waiting.clear(); self.cv.notify_all(); idle_since = time.time()
                    if not r.expected and not r.updates and time.time() - idle_since > a.idle: raise SystemExit('no trainers left')
                    self.cv.wait(0.5)
                slow = r.expected - set(r.updates); self.combine(r)
                nxt = Round(r.n + 1); nxt.expected = ({c for c in r.updates} & self.live) | self.waiting; self.waiting = set()
                self.round = nxt; self.finished = nxt.n >= a.rounds; r.closed.set(); self.cv.notify_all()
            losses = [u[2] for u in r.updates.values() if isinstance(u[2], (int, float))]
            self.log(event='round', round=nxt.n, trainers=sorted(r.updates), too_slow=sorted(slow), loss=round(sum(losses) / max(1, len(losses)), 4), up=self.up, down=self.downb)
            if nxt.n % a.snap == 0 or self.finished: self.snap(nxt.n)
        seconds = round(time.time() - self.t0, 2); end = time.time() + max(10, self.a.timeout)   # let the last updates finish sending on slow links
        while self.live and time.time() < end: time.sleep(0.05)
        self.log(event='finished', seconds=seconds, up=self.up, down=self.downb)

    def combine(self, r):
        """Average the updates, counting each trainer by how many steps it did. Each number is averaged only over the devices that trained it."""
        avg = np.zeros_like(self.base); weight = np.zeros_like(self.base)
        for c in sorted(r.updates): steps, v, _, idx = r.updates[c]; avg[idx] += v * steps; weight[idx] += steps
        most = max(u[0] for u in r.updates.values())
        if self.a.combine == 'add': avg /= most    # = average x (total steps / largest steps): a server step above 1
        elif self.a.combine == 'hybrid':           # busiest devices averaged and counted fully; the others averaged together and added, scaled by their steps
            af, cf, ap, cp = (np.zeros_like(self.base) for _ in range(4))
            for c in sorted(r.updates):
                steps, v, _, idx = r.updates[c]
                if steps == most: af[idx] += v; cf[idx] += 1
                else: ap[idx] += v * steps; cp[idx] += 1
            avg = af / np.maximum(cf, 1) + ap / np.maximum(cp, 1) / most
        else: avg /= np.maximum(weight, 1)
        if self.a.mode == 'every-step':                # gradients: every trainer takes the same optimizer step
            r.down = wire.encode(avg, 'f32', self.sizes); self.grad = avg; self.shadow_step(); return
        o, mu = self.a.outer_lr, self.a.outer_momentum   # 1 and 0 = plain averaging; DiLoCo uses Nesterov momentum here
        if mu: self.vel = mu * self.vel + avg; avg = avg + mu * self.vel
        want = o * avg + self.err; r.down = wire.encode(want, self.a.fmt, self.sizes)
        got = wire.decode(r.down, self.a.fmt, self.sizes); self.err = want - got; self.base += got
    def shadow_step(self):
        """In every-step mode the coordinator repeats the trainers' step so it always has the current AI."""
        if not hasattr(self, 'm'): self.m, _, _ = common.build(self.a.size, self.a.seed); self.opt = common.optimizer(self.m)
        common_step(self.m, self.opt, self.grad, self.round.n, self.a.rounds, self.a.lr); self.base = common.flat(self.m)
    def snap(self, n): np.save(os.path.join(self.a.out, f'model_{n * self.a.local_steps:06d}.npy'), self.base); self.log(event='snapshot', step=n * self.a.local_steps)

def common_step(m, opt, grad, step, total, lr):
    import torch
    i = 0; g = torch.from_numpy(grad)
    for p in m.parameters(): n = p.numel(); p.grad = g[i:i + n].view_as(p).clone(); i += n
    for q in opt.param_groups: q['lr'] = common.lr_at(step, total, lr)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--host', default='127.0.0.1'); p.add_argument('--port', type=int, default=0)
    p.add_argument('--size', default='small', choices=common.SIZES); p.add_argument('--seed', type=int, default=1337); p.add_argument('--trainers', type=int, default=2, help='how many must join before starting')
    p.add_argument('--mode', default='local', choices=['local', 'every-step']); p.add_argument('--fmt', default='f32', choices=wire.BYTES)
    p.add_argument('--local-steps', type=int, default=50); p.add_argument('--rounds', type=int, default=40); p.add_argument('--snap', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-3, help='highest learning rate inside each trainer')
    p.add_argument('--outer-lr', type=float, default=1.0, help='scales the combined update'); p.add_argument('--outer-momentum', type=float, default=0.0)
    p.add_argument('--combine', default='average', choices=['average', 'add', 'hybrid'], help='add: a weak device never waters down a strong one')
    p.add_argument('--timeout', type=float, default=60, help='seconds to wait for slow trainers after the first update'); p.add_argument('--idle', type=float, default=120); p.add_argument('--verbose', action='store_true')
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.mode == 'every-step' and (a.local_steps != 1 or a.fmt != 'f32'): p.error('every-step mode needs --local-steps 1 --fmt f32')
    if a.host not in ('127.0.0.1', 'localhost') and len(wire.token()) < 16: p.error('set NETWORK_TOKEN (16+ characters) before listening outside this computer')
    import torch; torch.set_num_threads(1)
    c = Coordinator(a); srv = socket.create_server((a.host, a.port)); open(os.path.join(a.out, 'port'), 'w').write(str(srv.getsockname()[1]))
    def accept():
        while True:
            try: s, _ = srv.accept()
            except OSError: return
            threading.Thread(target=c.serve, args=(s,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start(); c.run()
if __name__ == '__main__': main()
