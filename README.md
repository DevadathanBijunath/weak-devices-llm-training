# Weak, GPU-less devices in decentralised language-model training

Code and results for a measurement study: what job should a slow device (an old laptop, a phone) do in DiLoCo-style training of a small
GPT model? Train, train a slice, teach, or stay out?

- `coordinator.py`, `trainer.py`, `wire.py`, `common.py`, `model.py`: a small training network. A coordinator holds one shared model;
  trainers take local steps and send back 8-bit weight changes (error feedback both ways). Combining rules: `average`, `add`, `hybrid`.
- `phone/`: a single-file C trainer for unrooted Android phones (adapted from PhoneGPT, MIT), speaking the same protocol.
- `sim.py`: an exact single-process simulation of the network, used for the many-device experiments. `teach.py`: the "teach" job.
- `results/`: per-seed results (JSON) and logs. `NOTEBOOK.md`: the lab notebook with every experiment and decision.
- `tests/`: `python tests/test_network.py` (network), `python tests/test_phone.py` (C trainer against PyTorch).

Quick start (Python 3.11+, PyTorch, NumPy):

    python tests/test_network.py
    python sim.py many results/mine 1        # one seed of the main experiment
    python sim.py report results/mine

The phone trainer builds with Zig: `zig cc -target aarch64-linux-musl -O3 -static phone/phone_trainer.c -o phone_trainer -lm`.
The teacher model for `teach.py` (a 10.7M nanoGPT checkpoint) is not included; train one with nanoGPT's Shakespeare-char config.

Data: character-level Shakespeare (public domain), from nanoGPT's `shakespeare_char` preparation. Licences: MIT (this code),
`LICENSE-nanoGPT` (model code), `phone/LICENSE-phonegpt` (C core).
