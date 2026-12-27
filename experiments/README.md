# Experiments

Each folder holds the results of one batch of runs: one JSON file per setup and seed, with the held-out loss at every tenth of training.
Read any folder with `python src/sim.py report experiments/results/<folder>`; `python analysis/stats.py` gives paired differences with
95% confidence intervals.

| Folder | What it tested |
|---|---|
| `2026-12-20`, `-confirm`, `-rates`, `-tune` | Two equal trainers: sharing every step vs every 50 / 200 steps, 32- vs 8-bit, outer momentum |
| `2026-12-21-rules` | One weak device: average vs add |
| `2026-12-21-slices` | One weak device training a slice (first k heads, or top layers) |
| `2026-12-21-phone` | First run with a real phone in the network (USB) |
| `2026-12-22-real-victus-phone` | Laptop + phone over Tailscale (home internet), 8 rounds |
| `2026-12-22-sim/many` | The main study: 1-8 weak devices, every combining rule, weak-device speed, momentum, teaching (up to 8 seeds) |
| `2026-12-22-sim/mom-sweep-victus` | Outer momentum 0.5 / 0.7 / 0.9 with 4 weak devices, seeds 1-3, run on a second laptop (HP Victus) |
| `2026-12-22-sim/medium` | A 4x larger model (3.2M parameters), two learning rates |
| `2026-12-22-sim/tune` | The tuning seed (seed 7), used only to choose settings, never reported as a result |
| `2026-12-22-sim/check`, `control78` | Simulator vs real network, and repeat-noise checks |
| `2026-12-22-sim/trace.json` | Per-round update length and direction (Figure 4) |

Scores are cross-entropy on held-out text (nats per character), lower is better.
