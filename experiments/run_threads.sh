#!/usr/bin/env bash
cd ${WORK:-/home/jetson/item1} || exit 1
NODES="nx1 nx2 nx3 nx4 nano1"; NX="nx1 nx2 nx3 nx4"; W=$PWD; COORD=${COORD:-nx1}; PORT=5600; R=runs_e13
SRC=(nx2 nx3 nx4 nano1); SEQS=(MOT20-01 MOT20-02 MOT20-03 MOT20-05)
BW_MBPS=900; LAT_MS=0.3; [[ -f bench/link.env ]] && source bench/link.env
DUR1=${DUR1:-30}; DURB=${DURB:-120}; WARMUP=${WARMUP:-15}

NT_NX=0; NT_NANO=0
run () {
  local RUN=$1 DUR=$2 FPS=$3 SEED=$4 AG=$5 n i=0 t; shift 5
  if grep -q "finished" "$RUN/coord.log" 2>/dev/null; then echo "skipped (exists): $RUN"; return; fi
  mkdir -p "$RUN"
  python3 cluster.py coordinator --port $PORT --sources 4 --deadline-ms 100 --bw-mbps $BW_MBPS --lat-ms $LAT_MS --isolate --out "$RUN" --max-s $((DUR+180)) "$@" > "$RUN/coord.log" 2>&1 &
  local CPID=$!; sleep 1
  python3 coordinator_monitor.py $CPID "$RUN/monitor_nx1.csv" &
  for n in $AG; do t=$NT_NX; [[ $n == nano1 ]] && t=$NT_NANO
    ssh -n $n "cd $W || exit 1; rm -rf /tmp/run_out; setsid nohup python3 cluster.py agent --node $n --coord-host $COORD --coord-port $PORT --seed $SEED --decode-threads $t ${MOCK:-} > /tmp/agent_$n.log 2>&1 < /dev/null &"
    ssh -n $n "rm -f /tmp/tegra.log; setsid nohup tegrastats --interval 1000 --logfile /tmp/tegra.log > /dev/null 2>&1 < /dev/null &"; done
  sleep $WARMUP
  for n in "${SRC[@]}"; do
    ssh -n $n "cd $W || exit 1; mkdir -p /tmp/run_out; setsid nohup python3 cluster.py source --src $n --coord-host $COORD --coord-port $PORT --frames frames/${SEQS[$i]} --fps $FPS --duration $DUR --start $((SEED*97)) --out /tmp/run_out > /tmp/src_$n.log 2>&1 < /dev/null &"; i=$((i+1)); done
  wait $CPID; sleep 2
  for n in $NODES; do
    ssh -n $n "pkill -f '[c]luster.py (agent|source)'; pkill tegrastats"
    scp -q "$n:/tmp/run_out/*" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/agent_$n.log" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/src_$n.log" "$RUN/" 2>/dev/null
    if [[ " $AG " == *" $n "* ]]; then scp -q "$n:/tmp/tegra.log" "$RUN/tegra_$n.log" 2>/dev/null; fi
    ssh -n $n "rm -rf /tmp/run_out; rm -f /tmp/src_$n.log /tmp/agent_$n.log"; done
  echo "done: $RUN (agents $(grep -c '^agent ' "$RUN/coord.log"), threads NX $NT_NX Nano $NT_NANO, frames $(($(wc -l < "$RUN/frames_coord.csv")-1)))"
  if grep -l "Traceback" "$RUN"/*.log 2>/dev/null; then echo "WARNING: program error in $RUN"; fi; }

mkdir -p $R
CAP="--policy earliest_finish --cap 8"
for n in nx1 nx4 nano1; do for N in 0 1 2 3 4; do NT_NX=$N; NT_NANO=$N; run $R/single_${n}_N$N $DUR1 50 1 "$n" $CAP; done; done
[[ -s $R/threads.json ]] || python3 thread_bounds.py choose
VX=$(python3 -c "import json; print(json.load(open('$R/threads.json'))['nx'])"); VN=$(python3 -c "import json; print(json.load(open('$R/threads.json'))['nano'])")
[[ -n "$VX" && -n "$VN" ]] || { echo "STOP: thread count is not selected"; exit 1; }
NT_NX=$VX; NT_NANO=$VN
for n in nx2 nx3; do run $R/single_${n}_N$VX $DUR1 50 1 "$n" $CAP; done
[[ -s $R/bounds.json ]] || { python3 thread_bounds.py bounds && chmod a-w $R/bounds.json; }
[[ -s $R/bounds.json ]] || { echo "STOP: bounds are not computed"; exit 1; }
for s in 1 2 3; do for f in 50 60 70 80; do
  run $R/earliest_finish_cap8_f${f}_s$s $DURB $f $s "$NODES" $CAP --cycle max
  run $R/proposed_fin_f${f}_s$s $DURB $f $s "$NODES" --policy proposed --gamma 0 --probe-s 1 --s-clip-ms 100 --cycle max
done; done
