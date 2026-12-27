#!/bin/zsh
# seed 3 now; seeds 1 and 2 take over once their running 'strong + 8 weak, add' job has saved its result
cd "$(dirname "$0")/../.."
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py core results/2026-12-22-sim/many 3 1 > results/2026-12-22-sim/log_core3.txt 2>&1 &
for s in 1 2; do ( until [ -f results/2026-12-22-sim/many/strong-+-8-weak_add-s$s.json ]; do sleep 20; done; pkill -f "sim.py many results/2026-12-22-sim/many $s 1"; /private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py core results/2026-12-22-sim/many $s 1 > results/2026-12-22-sim/log_core$s.txt 2>&1 ) & done
wait; /private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py report results/2026-12-22-sim/many
