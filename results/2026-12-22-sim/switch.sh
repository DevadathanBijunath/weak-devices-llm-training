#!/bin/zsh
# each seed's runner finishes its current job ('+4 add' for seeds 1 and 2, '+8 add' for seed 3), then switches to the core2 set
cd "$(dirname "$0")/../.."
go() { until [ -f results/2026-12-22-sim/many/$2-s$1.json ]; do sleep 15; done; pkill -f "Python sim.py core results/2026-12-22-sim/many $1 1"; sleep 2; /private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py core2 results/2026-12-22-sim/many $1 1 > results/2026-12-22-sim/log_core2_$1.txt 2>&1; }
go 1 strong-+-4-weak_add & go 2 strong-+-4-weak_add & go 3 strong-+-8-weak_add & wait
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py report results/2026-12-22-sim/many
