# Phone trainer

`phone_trainer.c` lets an Android phone join our network and train a slice of the shared model. It needs no root and no app: it runs through adb.
The model code (`gpt_core.h`) comes from [PhoneGPT](https://github.com/udgamlabs/phonegpt) (MIT, see `LICENSE-phonegpt`), adjusted to match nanoGPT.
The network part, slices and 8-bit updates are ours.

    zig cc -target aarch64-linux-musl -mcpu=cortex_a73 -O3 -ffast-math -static -w -o phone phone_trainer.c -lpthread -lm
    adb push phone ../src/data/train.bin /data/local/tmp/ournet/
    adb reverse tcp:47101 tcp:47101          # the phone reaches the coordinator through the USB cable
    adb shell "cd /data/local/tmp/ournet && taskset f0 ./phone --port 47101 --heads 2 --steps 12 --threads 4"

`taskset f0` picks the M31's four fast cores. It waits if the battery passes 42 C (`--maxtemp`), reconnects for 30 seconds if the link drops,
and supports 8-bit and 32-bit updates. `../tests/test_phone.py` checks its training against PyTorch.

## First joint run, 21 Dec 2026 (Mac + Samsung Galaxy M31)
- The phone's updates match PyTorch: under 0.01% apart in 32-bit, 0.52% in 8-bit because of rounding.
- One shared 0.8M-parameter AI, 12 rounds in about 70 seconds. The Mac trained all of it (50 steps a round); the phone trained a half-width slice
  of 205,440 numbers (12 steps a round). Both took part in every round. Average training loss fell from 3.50 to 2.25.
- The phone took 0.13-0.23 s per slice step and waited 3-4 s a round for the busy Mac. Battery stayed at 88% and 32.7 C, charging over USB.
- This shows that it works. It does **not** show that the phone makes training faster or better. Logs: `../experiments/results/2026-12-21-phone/`.

## Teach vs train cost on the phone, 22 Dec 2026 (~08:15, on charger, 4 fast cores, `./phone --bench 20 --threads 4`)
Batch 12 x 64 characters, random weights (timing only), three repeats:

| | Repeat 1 | Repeat 2 | Repeat 3 |
|---|---|---|---|
| One training step, 0.8M model | 413 ms | 448 ms | 453 ms |
| One forward pass, 10.7M teacher | 1,132 ms | 1,155 ms | 1,234 ms |
| Ratio | 2.74 | 2.58 | 2.72 |

So labelling one batch with the teacher costs about **2.7 training steps** on the phone (the FLOP estimate was 4.5). In the time of 12 training
steps, the phone can label about 4-5 batches. Battery 33.3 C.
