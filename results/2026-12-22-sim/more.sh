#!/bin/zsh
# after the core2 runners finish: 5 more seeds (4-8) for the small effects
cd "$(dirname "$0")/../.."
while pgrep -f "Python sim.py core2" >/dev/null; do sleep 30; done
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py more-seeds results/2026-12-22-sim/many 4,5 1 > results/2026-12-22-sim/log_more1.txt 2>&1 &
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py more-seeds results/2026-12-22-sim/many 6,9 1 > results/2026-12-22-sim/log_more2.txt 2>&1 &
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py more-seeds results/2026-12-22-sim/many 10 1 > results/2026-12-22-sim/log_more3.txt 2>&1 &
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python teach.py results/2026-12-22-sim/many 4,5,6,9,10 models/teacher_s1338.pt "teach 0 (control),teach 8 per round,teach 2 per round" > results/2026-12-22-sim/log_more4.txt 2>&1 &
wait
