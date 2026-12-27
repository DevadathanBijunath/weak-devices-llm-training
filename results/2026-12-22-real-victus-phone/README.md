# First real run over home internet, 22 Dec 2026 (~07:15 IST)
Coordinator: MacBook (over Tailscale). Trainers: an HP Victus laptop (i5-12450H, PyTorch CPU, 4 threads, **on battery**, whole model,
50 steps/round) and the Samsung M31 (C trainer, 4 fast cores, on charger, **whole model, 12 steps/round**), both connecting over Tailscale
(the phone over Wi-Fi, not USB). 0.8M model, 8-bit updates, rule `add`, 8 rounds.

- All 8 rounds completed with both devices in every round, 73 s in total, **7.2-8.6 s per round**.
- Phone: 12 steps took 4.8-5.5 s (about 0.42 s/step); it then waited 2.4-3.8 s for the Victus. Victus: about 0.1-0.14 s/step.
  So on this model the phone is roughly **a quarter to a third** of the Victus's speed, close to the "weak = quarter speed" assumption of the simulations.
- Average training loss of the round: 3.47 -> 2.25. Uploaded 12.9 MB in total (both devices), downloaded 19.3 MB.
- Ping Mac <-> phone was 230-420 ms. First attempt failed only because the busy Mac's coordinator took >30 s to start; `demo.sh` now waits for it.
- Not measured: energy; quality on held-out text (too short a run to matter).
