"""The 'teach' job for a weak device: instead of training, it runs an existing better model (the teacher) on batches of text and sends the
top-k predictions for every character. The strong device keeps every labelled batch and learns from them on some of its steps (distillation).
Same strong device, model, data, schedule and score as sim.py, so results compare directly with its 'one, 2000 steps' and 'strong + 1 weak' runs.
Cost: one teacher batch ~ 13.5 / 3 = 4.5 student training steps (forward only, 13.5x the non-embedding weights), so a quarter-speed device that
could do 12 training steps a round labels about 2-3 batches a round.
Usage: python teach.py <out folder> <seeds> <teacher.pt> [arm names]"""
import json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
import common, sim
from model import GPT, GPTConfig

def load_teacher(path):
    c = torch.load(path, map_location='cpu'); t = GPT(GPTConfig(**c['model_args'])); t.load_state_dict(c['model']); t.eval(); return t

def run(seed, teacher, per_round=2, share=0.25, alpha=0.5, k=8, steps=2000, lr=4e-3, H=50, snaps=()):
    """per_round: batches the weak device labels each round. share: fraction of the strong device's steps that use a labelled batch."""
    torch.manual_seed(seed); m, T, B = common.build('small', seed); opt = common.optimizer(m); d = common.data('train')
    rng = np.random.default_rng([seed, 0]); wrng = np.random.default_rng([seed, 1]); pick = np.random.default_rng([seed, 2])
    pool_x, pool_y, pool_i, pool_p = [], [], [], []; out = {}
    for r in range(steps // H):
        if per_round:                                                   # the weak device's work this round, ready at the round's start
            for _ in range(per_round):                                  # (labels made during round r are used from round r+1)
                x, y = common.windows(d, wrng.integers(0, len(d) - T - 1, B), T)
                with torch.no_grad(): p = F.softmax(teacher_logits(teacher, x), -1)
                pv, pi = p.topk(k, -1); pool_x.append(x); pool_y.append(y); pool_i.append(pi); pool_p.append((pv / pv.sum(-1, keepdim=True)).half())
        usable = len(pool_x) - per_round                                # only batches labelled in earlier rounds
        for i in range(H):
            step = r * H + i
            if usable > 0 and pick.random() < share:
                j = pick.integers(usable); x, y = pool_x[j], pool_y[j]; logits = m(x, y)[0]
                logp = F.log_softmax(logits, -1); kd = -(pool_p[j].float() * logp.gather(-1, pool_i[j])).sum(-1).mean()
                loss = (1 - alpha) * F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) + alpha * kd
            else:
                x, y = common.windows(d, rng.integers(0, len(d) - T - 1, B), T); loss = m(x, y)[1]
            opt.zero_grad(set_to_none=True); loss.backward()
            for q in opt.param_groups: q['lr'] = common.lr_at(step, steps, lr)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if (r + 1) * H in snaps: out[(r + 1) * H] = common.flat(m)
    out[steps] = common.flat(m); return out

def teacher_logits(t, x):
    """All positions' logits (nanoGPT returns only the last position when no targets are given)."""
    pos = torch.arange(x.size(1)); h = t.transformer.drop(t.transformer.wte(x) + t.transformer.wpe(pos))
    for b in t.transformer.h: h = b(h)
    return t.lm_head(t.transformer.ln_f(h))

ARMS = {'teach 2 per round': dict(per_round=2), 'teach 8 per round': dict(per_round=8), 'teach 4 per round': dict(per_round=4), 'teach 0 (control)': dict(per_round=0), 'teach 2, share 0.5': dict(per_round=2, share=0.5)}

if __name__ == '__main__':
    out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True); seeds = [int(s) for s in sys.argv[2].split(',')]; T0 = load_teacher(sys.argv[3])
    names = sys.argv[4].split(',') if len(sys.argv) > 4 else list(ARMS); torch.set_num_threads(1)
    for s in seeds:
        for n in names:
            f = os.path.join(out, f'{n.replace(", ", "_").replace(" ", "-")}-s{s}.json')
            if os.path.exists(f): continue
            t = time.time(); res = run(s, T0, **ARMS[n], snaps=tuple(range(200, 2001, 200)))
            r = dict(arm=n, seed=s, steps=2000, devices=[sim.STRONG], **ARMS[n], loss={k: round(sim.score(v), 4) for k, v in res.items()}, seconds=round(time.time() - t))
            json.dump(r, open(f, 'w')); print(f'{time.strftime("%H:%M:%S")} {n} seed {s}: {r["loss"][2000]} ({r["seconds"]} s)', flush=True)
