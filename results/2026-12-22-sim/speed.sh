#!/bin/zsh
cd "$(dirname "$0")/../.."
for p in 52681 55386 55387 55388 55389 ; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py speed results/2026-12-22-sim/many 1 1 > results/2026-12-22-sim/log_speed1.txt 2>&1 &
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py speed results/2026-12-22-sim/many 2 1 > results/2026-12-22-sim/log_speed2.txt 2>&1 &
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py speed results/2026-12-22-sim/many 3 1 > results/2026-12-22-sim/log_speed3.txt 2>&1 &
wait
