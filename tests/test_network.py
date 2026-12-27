"""Checks the network with a tiny model on this computer. Run: python tests/test_network.py"""
import json, os, shutil, signal, socket, subprocess, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(os.path.dirname(HERE), 'src'); sys.path.insert(0, ROOT)
import numpy as np, torch, common, wire
torch.set_num_threads(1)
PROCS = []
def spawn(script, *args, env=None):
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, script), *map(str, args)], env={**os.environ, **(env or {})}, stderr=subprocess.PIPE, text=True); PROCS.append(p); return p
def start(*args, env=None):
    out = tempfile.mkdtemp(prefix='net-'); c = spawn('coordinator.py', '--out', out, '--size', 'tiny', *args, env=env); f = out + '/port'
    end = time.time() + 40
    while not (os.path.exists(f) and open(f).read()):
        assert c.poll() is None and time.time() < end, 'coordinator did not start'; time.sleep(0.05)
    return c, out, int(open(f).read())
def log(out): return [json.loads(l) for l in open(out + '/log.jsonl') if l.endswith('\n')]
def wait(fn, what, t=60):
    end = time.time() + t
    while not fn(): assert time.time() < end, 'timed out: ' + what; time.sleep(0.05)
def ok(p, t=90): _, e = p.communicate(timeout=t); assert p.returncode == 0, e
def rounds(out): return [l for l in log(out) if l.get('event') == 'round']
def final(out): return np.load(sorted(f'{out}/{f}' for f in os.listdir(out) if f.endswith('.npy'))[-1])

def test_number_formats():
    rng = np.random.default_rng(0); sizes = [100, 7, 5000]; v = (rng.normal(size=5107) * 1e-3).astype(np.float32); v[100:107] = 0
    assert (wire.decode(wire.encode(v, 'f32', sizes), 'f32', sizes) == v).all()
    assert np.abs(wire.decode(wire.encode(v, 'f16', sizes), 'f16', sizes) - v).max() < 1e-5
    b = wire.encode(v, 'int8', sizes); assert len(b) == 5107 + 12 and np.abs(wire.decode(b, 'int8', sizes) - v).max() <= np.abs(v).max() / 127 / 2 * 1.01
    for bad in (b[:-1], np.full(5107, np.nan, '<f4').tobytes()):
        try: wire.decode(bad, 'f32', sizes); raise AssertionError('bad update accepted')
        except ValueError: pass

def test_every_step_matches_one_computer():
    """Two trainers sharing every step must equal one computer using a batch twice as big."""
    N = 30; c, out, port = start('--mode', 'every-step', '--local-steps', 1, '--rounds', N, '--snap', N); ts = [spawn('trainer.py', '--port', port) for _ in 'ab']
    for p in (c, *ts): ok(p)
    m, T, B = common.build('tiny', 1337); opt = common.optimizer(m); d = common.data('train'); first = common.flat(m)
    for s in range(N):
        ix = np.random.default_rng([1337, s]).integers(0, len(d) - T - 1, 2 * B); x, y = common.windows(d, ix, T)
        opt.zero_grad(set_to_none=True); m(x, y)[1].backward()
        for q in opt.param_groups: q['lr'] = common.lr_at(s, N)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    diff = np.abs(final(out) - common.flat(m)).max(); moved = np.abs(common.flat(m) - first).max()
    print(f'   largest difference {diff:.1e}, training moved weights by up to {moved:.1e}'); assert diff < moved * 1e-2

def test_trainer_killed_and_new_one_joins():
    c, out, port = start('--rounds', 60, '--local-steps', 10, '--fmt', 'int8'); a, b = (spawn('trainer.py', '--port', port, '--slow', 0.005) for _ in 'ab')
    wait(lambda: len(rounds(out)) >= 5, 'first rounds'); b.kill(); n = len(rounds(out)); wait(lambda: len(rounds(out)) >= n + 8, 'rounds after a trainer died')
    assert len(rounds(out)[-1]['trainers']) == 1; new = spawn('trainer.py', '--port', port); wait(lambda: len(rounds(out)[-1]['trainers']) == 2, 'newcomer contributing')
    for p in (c, a, new): ok(p)
    assert len(rounds(out)) == 60 and rounds(out)[-1]['loss'] < rounds(out)[0]['loss']

def test_frozen_trainer_is_skipped_then_returns():
    c, out, port = start('--rounds', 120, '--local-steps', 5, '--timeout', 1); a, b = (spawn('trainer.py', '--port', port, '--slow', 0.02) for _ in 'ab')
    wait(lambda: len(rounds(out)) >= 3, 'first rounds'); b.send_signal(signal.SIGSTOP); wait(lambda: any(r['too_slow'] for r in rounds(out)), 'slow trainer skipped'); n = len(rounds(out))
    wait(lambda: len(rounds(out)) >= n + 5, 'rounds without it'); b.send_signal(signal.SIGCONT); wait(lambda: len(rounds(out)[-1]['trainers']) == 2, 'frozen trainer returned')
    for p in (c, a, b): ok(p)
    assert any(l['event'] == 'late_update_dropped' for l in log(out))

def test_cut_connection_reconnects():
    c, out, port = start('--rounds', 60, '--local-steps', 10, '--trainers', 2); links = []; srv = socket.create_server(('127.0.0.1', 0))
    def pump(x, y):
        try:
            while (b := x.recv(65536)): y.sendall(b)
        except OSError: pass
        for q in (x, y):
            try: q.shutdown(socket.SHUT_RDWR)
            except OSError: pass
    def proxy():
        while True:
            x, _ = srv.accept(); y = socket.create_connection(('127.0.0.1', port)); links.append((x, y))
            for p in ((x, y), (y, x)): threading.Thread(target=pump, args=p, daemon=True).start()
    threading.Thread(target=proxy, daemon=True).start()
    a = spawn('trainer.py', '--port', port, '--slow', 0.005); b = spawn('trainer.py', '--port', srv.getsockname()[1], '--slow', 0.005)
    wait(lambda: len(rounds(out)) >= 5, 'first rounds'); links[0][0].shutdown(socket.SHUT_RDWR); wait(lambda: len(links) == 2, 'reconnect')
    for p in (c, a, b): ok(p)
    assert len(rounds(out)) == 60 and len(rounds(out)[-1]['trainers']) == 2

def test_bad_visitors_are_refused():
    env = {'NETWORK_TOKEN': 'correct-horse-battery'}; c, out, port = start('--rounds', 20, '--local-steps', 5, '--trainers', 1, env=env)
    def visit(tok):
        s = socket.create_connection(('127.0.0.1', port)); h, _ = wire.recv(s); wire.send(s, {'proof': wire.proof(tok, h['nonce'])}); return s
    s = visit('wrong'); assert s.recv(1) == b''                                             # wrong password: closed, nothing sent
    s = socket.create_connection(('127.0.0.1', port)); s.sendall(b'\xff' * 64); wait(lambda: any(l['event'] == 'connection_lost' for l in log(out)), 'junk refused')
    s = visit('correct-horse-battery'); h, body = wire.recv(s); wire.send(s, {'round': 0, 'steps': 5}, np.full(len(body) // 4, np.nan, '<f4').tobytes())
    wait(lambda: any(l['event'] == 'bad_update' for l in log(out)), 'NaN update refused'); t = spawn('trainer.py', '--port', port, env=env); ok(c); ok(t); assert np.isfinite(final(out)).all()

def test_slice_is_a_working_smaller_model():
    """Cutting a slice out of the whole AI must give the right numbers in the right places."""
    full, T, B = common.build('tiny', 5); v = common.flat(full); hold, train = common.slice_index('tiny', 1); s, _, _ = common.build('tiny', 9, 1); common.load(s, v[np.concatenate(hold)])
    assert [len(h) for h in hold] == common.sizes_of(s) and len(np.unique(np.concatenate(hold))) == sum(common.sizes_of(s))
    f, q = dict(full.named_parameters()), dict(s.named_parameters()); C, c = 32, 16
    for k in range(3): assert torch.equal(q['transformer.h.1.attn.c_attn.weight'][k * c:(k + 1) * c], f['transformer.h.1.attn.c_attn.weight'][k * C:k * C + c, :c])
    assert torch.equal(q['transformer.h.0.mlp.c_proj.weight'], f['transformer.h.0.mlp.c_proj.weight'][:c, :4 * c])
    whole, _ = common.slice_index('tiny'); assert (np.concatenate(whole) == np.arange(len(v))).all()
    # with everything outside the slice set to zero, and head outputs unchanged, the whole AI must act exactly like the slice
    z = np.zeros_like(v); i = np.concatenate(hold); z[i] = v[i]; common.load(full, z); x, y = common.windows(common.data('val'), range(0, 320, 32), T)
    for m, w in ((full, C), (s, c)):
        for b in m.transformer.h: b.ln_1 = b.ln_2 = torch.nn.Identity()
        m.transformer.ln_f = torch.nn.Identity(); m.eval()
    assert torch.allclose(full(x, y)[0], s(x, y)[0], atol=1e-5)

def test_cut_update_is_exact():
    rng = np.random.default_rng(0); sizes = [40, 60]; v = rng.normal(size=100).astype(np.float32); idx = np.r_[3:20, 50:55]
    for fmt in wire.BYTES: b = wire.encode(v, fmt, sizes); assert (wire.decode(wire.cut(b, fmt, 2, idx), fmt, [17, 5]) == wire.decode(b, fmt, sizes)[idx]).all()

def test_slice_only_changes_its_own_part():
    for args, part in ((['--heads', 1], common.slice_index('tiny', 1)[1]), (['--top', 1], common.slice_index('tiny', None, 1)[1])):
        c, out, port = start('--rounds', 6, '--local-steps', 5, '--trainers', 1, '--fmt', 'int8'); ok(spawn('trainer.py', '--port', port, *args, '--steps', 3)); ok(c)
        moved = np.flatnonzero(final(out) != np.load(out + '/model_000000.npy')); part = np.concatenate(part); assert len(moved) > 0.5 * len(part) and np.isin(moved, part).all()

def test_weak_device_adds_without_watering_down():
    import types; from coordinator import Coordinator, Round
    for rule, want in (('average', [2.0, 1.0]), ('add', [3.0, 1.0])):
        c = Coordinator.__new__(Coordinator); c.a = types.SimpleNamespace(combine=rule, mode='local', outer_lr=1, outer_momentum=0, fmt='f32'); c.sizes = [2]; c.base = np.zeros(2, np.float32); c.err = c.base.copy(); r = Round(0)
        r.updates = {0: (50, np.array([1, 1], np.float32), 0, np.array([0, 1])), 1: (25, np.array([4], np.float32), 0, np.array([0]))}; c.combine(r); assert np.allclose(c.base, want), (rule, c.base)

def test_whole_and_slices_train_together():
    c, out, port = start('--rounds', 40, '--local-steps', 10, '--trainers', 3, '--fmt', 'int8', '--outer-momentum', 0.7); ts = [spawn('trainer.py', '--port', port, *x) for x in ([], ['--heads', 1, '--steps', 5], ['--top', 1, '--steps', 4])]
    for p in (c, *ts): ok(p)
    assert all(len(r['trainers']) == 3 for r in rounds(out)) and rounds(out)[-1]['loss'] < rounds(out)[0]['loss'] - 0.5

if __name__ == '__main__':
    bad = 0
    for name, f in [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and (len(sys.argv) < 2 or any(a in k for a in sys.argv[1:]))]:
        t = time.time()
        try: f(); print(f'PASS {name} ({time.time() - t:.1f} s)', flush=True)
        except Exception as e: bad += 1; print(f'FAIL {name}: {type(e).__name__}: {str(e)[-600:]}', flush=True)
        finally:
            for p in PROCS:
                if p.poll() is None: p.kill()
            PROCS.clear()
    sys.exit(bad > 0)
