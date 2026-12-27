#!/bin/zsh
# Real devices over Tailscale: coordinator on this Mac, the Victus (whole model, PyTorch CPU), the M31 phone (C trainer).
# Usage: demo.sh <out folder> <rounds> <phone steps> <phone heads (0 = whole)> <victus threads>
set -e; OUT=$1; ROUNDS=$2; PSTEPS=$3; PHEADS=$4; VT=$5; V=/private/tmp/claude-502/s/306842811537/scratchpad/v/bin/python; S=/private/tmp/claude-502/s/306842811537/scratchpad
MAC=${COORD_IP:?set COORD_IP to the coordinator machine's address}; PORT=47300; export NETWORK_TOKEN=$(openssl rand -hex 16); mkdir -p $OUT; HERE=${0:A:h}
$V $HERE/coordinator.py --out $OUT --host $MAC --port $PORT --size small --trainers 2 --rounds $ROUNDS --local-steps 50 --fmt int8 --combine add --snap $ROUNDS --timeout 120 --idle 120 --lr 4e-3 &
CO=$!; until [ -s $OUT/port ]; do sleep 0.5; kill -0 $CO || exit 1; done   # wait until it is listening (slow to start on a busy Mac)
cat > $S/demo_v.ps1 <<P
\$env:NETWORK_TOKEN='$NETWORK_TOKEN'; Set-Location C:\cpu-train-net\network; \$t=Get-Date
& C:\cpu-train-net\.venv\Scripts\python.exe trainer.py --host $MAC --port $PORT --name victus --threads $VT 2>&1 | Select -Last 3
"victus done after \$([int]((Get-Date)-\$t).TotalSeconds) s; on charger: \$((Get-CimInstance -Namespace root\wmi BatteryStatus -ea 0).PowerOnline)"
P
(bash $S/rps_sid.sh $S/demo_v.ps1 2>&1 | grep -v -E 'CLIXML|<Objs|^\s*$' > $OUT/victus.txt) &
adb -s ${PHONE_SERIAL:?set PHONE_SERIAL (adb devices)} shell "cd /data/local/tmp/ournet && NETWORK_TOKEN=$NETWORK_TOKEN taskset f0 ./phone --host $MAC --port $PORT --steps $PSTEPS --heads $PHEADS --threads 4" > $OUT/phone.txt 2>&1 &
wait; cat $OUT/victus.txt; tail -3 $OUT/phone.txt
