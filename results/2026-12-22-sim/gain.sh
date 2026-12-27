#!/bin/zsh
cd "$(dirname "$0")/../.."
while kill -0 38883 2>/dev/null; do sleep 20; done
/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python sim.py gain-confirm results/2026-12-22-sim/many 1,2,3 1
