# Running the network on real devices

Every machine needs this repo and the same `NETWORK_TOKEN` (any random string). Trainers prove they know it before they get the model.

**Coordinator** (any machine the others can reach, e.g. over Tailscale or a home network):

    export NETWORK_TOKEN=$(openssl rand -hex 16)
    python src/coordinator.py --out run1 --host <this machine's IP> --port 47300 --size small --trainers 2 \
        --rounds 8 --local-steps 50 --fmt int8 --combine hybrid --lr 4e-3

**A laptop trainer** (PyTorch on CPU):

    NETWORK_TOKEN=<same token> python src/trainer.py --host <coordinator IP> --port 47300 --name laptop --threads 4

**An Android phone** (no root; build `phone/phone_trainer.c` first, see `phone/README.md`):

    adb push phone_trainer src/data/train.bin /data/local/tmp/ournet/
    adb shell "cd /data/local/tmp/ournet && NETWORK_TOKEN=<same token> ./phone_trainer --host <coordinator IP> --port 47300 --steps 12 --threads 4"

`--steps 12` makes the phone a quarter-speed device; `--heads 2` makes it train a half-width slice. Run
`python src/coordinator.py --help` for every option (combining rule, outer momentum, 8- or 32-bit updates, timeouts).
