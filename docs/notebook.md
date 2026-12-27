> The lab notebook, kept while the experiments ran (December 2026). Paths in it refer to the layout at the time: the code was then in one folder, now in `src/`, and results were in `results/`, now in `experiments/results/`.

# The network: first version (20 Dec 2026)

Several trainers improve one shared AI. `coordinator.py` holds it and combines updates; each `trainer.py` is one device.
`model.py` is nanoGPT's (commit 3adf61e, MIT, see `LICENSE-nanoGPT`). Needs Python, PyTorch and NumPy.

    python tests/test_network.py                                     # six checks, about 1 minute
    python compare.py results/<name> 1337,1338,1339 2000 confirm     # the comparison below

**How a round works:** trainers get the AI, train 50 steps on their own text, and send back only what changed, in 8-bit. Rounding
errors are kept and added to the next update. The coordinator averages the changes with momentum (as in DiLoCo) and sends back the result.
Newcomers get the whole AI at the next round. Slow trainers are skipped after a time limit, and late updates are dropped.

**Safety:** messages are JSON plus raw numbers, so they cannot run code. Broken updates are refused. The coordinator listens only on its own
computer unless `NETWORK_TOKEN` (16+ characters) is set. The connection itself is not encrypted, so use it only over Tailscale.

## Results (one Mac, 0.8M-parameter model, Shakespeare, 2,000 steps per trainer, 3 seeds not used for tuning)

Score = loss on the whole held-out text; lower is better. All setups use learning rate 4e-3.

| Setup | Final score (each seed) | Mean | Uploaded per trainer |
|---|---|---|---|
| One trainer | 1.774, 1.766, 1.798 | 1.779 | - |
| One trainer, 4,000 steps | 1.666, 1.654, 1.660 | 1.660 | - |
| Two, every step, 32-bit | 1.656, 1.660, 1.660 | 1.659 | 6,433 MB |
| Two, every 50, 8-bit, plain average | 1.731, 1.737, 1.726 | 1.731 | 32 MB |
| **Two, every 50, 8-bit, momentum 0.7** | **1.703, 1.699, 1.701** | **1.701** | **32 MB** |
| Two, every 200, 8-bit, momentum 0.7 | 1.752, 1.753, 1.764 | 1.756 | 8 MB |

- **Sharing every step: two trainers equal one trainer doing twice the steps**, so the second one is fully used.
- **Sharing every 50 steps: equal to one trainer doing roughly 3,100 steps** (estimated between the 2,000- and 4,000-step results), so about 1.5 times.
  It sends 200 times less data.
- A stricter count: steps until the pair first matches one trainer's final score were 1,700, 1,700 and 1,500 out of 2,000 (1.2 times). This is
  harsh on the pair, because its learning rate is still high at that point.
- **8-bit against 32-bit:** no visible loss (1.8823 against 1.8822, three seeds, old learning rate).
- **Tuning matters:** our first comparison used learning rate 1e-3, too low for every setup. Tuning runs used seed 7 only
  (`results/2026-12-20-tune`, `-rates`). Sharing every 200 steps was not tuned separately; every-step may gain from an even higher rate.

**Limits:** both trainers were on one computer, so this shows learning per step, not real time or energy. The model is small, the trainers were
equally fast, and no internet delay was included. Frozen or killed trainers were tested for recovery, not for final quality.

## Weak devices and slices (21 Dec 2026)

One strong trainer (50 steps a round) plus one weak device given about 12 full steps of work a round, a quarter of the strong one's.
`--heads` trains a narrower slice, `--top` only the last layers, `--steps` fewer steps. Same model, text and score as above.

**Test 1: plain use of the two-equal-trainers settings (average, momentum 0.7), seeds 2001-2003**

| Setup | Each seed | Mean |
|---|---|---|
| Strong device alone (no momentum) | 1.774, 1.766, 1.798 | 1.779 |
| + weak, whole AI, 12 steps | 1.766, 1.772, 1.801 | 1.779 |
| + weak, quarter slice, 50 steps | 1.782, 1.769, 1.812 | 1.788 |
| + weak, half slice, 26 steps | 1.785, 1.793, 1.796 | 1.792 |
| + weak, last layer, 23 steps | 1.796, 1.799, 1.787 | 1.794 |

This was unfair to the weak device: momentum hurts a lone or nearly lone trainer, and averaging waters down the strong device's work.

**Test 2: no momentum; `average` against the new rule `add` (`--combine add`), seeds 7 and 8 only**

| Setup | Each seed | Mean |
|---|---|---|
| Strong device alone | 1.769, 1.780 | 1.774 |
| Strong device alone, momentum | 1.792, 1.789 | 1.790 |
| + weak, whole AI, average | 1.771, 1.772 | 1.772 |
| **+ weak, whole AI, add** | **1.763, 1.765** | **1.764** |
| + weak, half slice, average | 1.774, 1.784 | 1.779 |
| + weak, half slice, add | 1.769, 1.774 | 1.772 |

- `add` beat `average` in all four pairs. It counts the busiest device fully and puts the others' work on top.
- A quarter-speed device then gave a small gain, about 0.01. Perfect use of it would give very roughly 0.04, so most of its work is still lost.
- **A slice did not beat simply doing fewer steps on the whole AI**, at equal work, in either test. This goes against hypothesis H4 so far. Slices still
  save data and memory (a half slice sends about a quarter as much), so they may suit devices that cannot hold or send the whole AI.
- **Limits:** test 2 has only two seeds and its differences are close to the noise. One weak device, one small model, one computer. Several weak
  devices together were not tested.
- Not in these tests: the real phone. See `phone/README.md`.

## Many weak devices, teaching, and real devices (22 Dec 2026)

**New tools.** `sim.py` runs the network's exact algorithm in one program, so many devices fit on one computer (check: it reproduced the real
network's 1.7626 as 1.7628). `teach.py` tests the *teach* job (the weak device labels text with a better model). `phone/` has a C trainer for
Android, checked against PyTorch. `demo.sh` runs real devices over Tailscale. `energy/` measures joules per step on Windows laptops (RAPL).
Correction: `--combine add` equals the average multiplied by (total steps / largest steps), so for two equal devices it is their *sum*.

**Results** (3 seeds, weak device = 12 of the strong device's 50 steps per round): full tables in `../paper/draft.md` (5.4, 5.4b), raw results
in `results/2026-12-22-sim/many/*.json`, figures from `../paper/figures.py`.
- Averaging gets worse with every weak device (1.767 alone; 1.778 / 1.797 / 1.826 with 2 / 4 / 8 weak).
- Add: 1.761 with 2 weak (best), 1.783 with 4, 2.124 with 8 (overshoots). Hybrid (`rule='hybrid'` in `sim.py`, not yet in the coordinator):
  1.765 with 4 or 8, safe but no gain. Quarter-speed devices contributed under ~10% of their work (two equal devices: ~55%).
- Teach: up to -0.008 against its control, near the ~0.01 repeat noise. Extra seeds 4, 5, 6, 9, 10 running.
- Real run over Tailscale: Victus + phone, 8 rounds, 7-9 s each (`results/2026-12-22-real-victus-phone/`).

### Afternoon additions (22 Dec 2026)
- `coordinator.py --combine hybrid`: the hybrid rule in the real network. It gives exactly the simulator's update (checked against
  `sim.py`'s formula on random updates); the network tests still pass.
- `sim.py` new sets: `speed` (one weak device at ¼, ½ and ¾ speed), `rescale` (failed), `momentum` / `mom-confirm` / `mom4` (outer momentum
  with weak devices), `medium` (4x larger model, 3.2M parameters, new size in `common.py`). File names now replace "/" in setup names.
- `results/2026-12-22-sim/trace.py` records each update's length and direction (figure 4 of the paper).
- Main new result: **with outer momentum 0.7, averaging 8 quarter-speed devices beats the strong device alone** (seeds 1-3: 1.750 vs
  1.767), while momentum hurts the strong device alone (1.796). Without momentum, the same 8 devices make training worse (1.826).
  Statistics: `python ../paper/stats.py`. Paper tables: `../paper/draft.md` section 5.
