#!/usr/bin/env bash
cd ${WORK:-/home/jetson/item1} || exit 1
NODES="nx1 nx2 nx3 nx4 nano1"; NX="nx1 nx2 nx3 nx4"; W=$PWD; COORD=${COORD:-nx1}; PORT=5600
SRC=(nx2 nx3 nx4 nano1); SEQS=(MOT20-01 MOT20-02 MOT20-03 MOT20-05)
BW_MBPS=900; LAT_MS=0.3; [[ -f bench/link.env ]] && source bench/link.env
DURB=${DURB:-120}; WARMUP=${WARMUP:-15}

OUT=runs_live; ENG=engines16; TIMES=runs_live/preparation_times.json; FPS=6.2; SEEDS=${SEEDS:-1 2 3 4 5 6 7 8 9 10}
mkdir -p $OUT
g () { python3 -c "import json; v=json.load(open('$TIMES')); print($1)"; }
N_NX=$(g "v['method']['NX']"); N_NANO=$(g "v['method']['NANO']"); S0S=$(g "v['whole_4']['s0_ms']"); S0SZ=$(g "v['whole_4']['s0_sizes']")
[[ -s $OUT/shifts.json ]] || { python3 - <<P > $OUT/shifts.json && chmod a-w $OUT/shifts.json
import json, random
r = random.Random(20261225); T = 1000 / $FPS
print(json.dumps({str(s): {n: [round(r.uniform(0, T), 1) for _ in range(6)] for n in "nx2 nx3 nx4 nano1".split()} for s in range(1, 11)}, indent=1))
P
}

run () {
  local RUN=$1 P=$2 DIR=$3 SEED=$4 AX=$5 SX=$6 n i=0 k K N T0 Z; shift 6
  if grep -q "coordinator finished" "$RUN/coord.log" 2>/dev/null; then echo "skipped: $RUN"; return; fi
  mkdir -p "$RUN"; K=$(wc -w <<< "$NODES")
  python3 $P coordinator --port $PORT --sources 4 --bw-mbps $BW_MBPS --lat-ms $LAT_MS --isolate --out "$RUN" --max-s $((DURB+260)) "$@" > "$RUN/coord.log" 2>&1 &
  local CPID=$!; sleep 1
  for n in $NODES; do ssh -n $n "cd $W || exit 1; setsid nohup python3 $P agent --node $n --coord-host $COORD --coord-port $PORT --seed $SEED $AX > /tmp/agent_$n.log 2>&1 < /dev/null &"; done
  sleep $WARMUP
  for k in $(seq 1 45); do [[ $(grep -c '^agent ' "$RUN/coord.log") -ge $K ]] && break; sleep 2; done; sleep 2
  for n in $NODES; do ssh -n $n "rm -rf /tmp/run_out; mkdir -p /tmp/run_out"; done
  T0=$(( $(date +%s%3N) + ${MARGIN:-12000} )); echo $T0 > "$RUN/t0_ms.txt"
  for n in "${SRC[@]}"; do
    [[ $n == nano1 ]] && N=$N_NANO || N=$N_NX
    Z=$(python3 -c "import json; print(*json.load(open('$OUT/shifts.json'))['$SEED']['$n'], sep=',')")
    ssh -n $n "cd $W || exit 1; setsid nohup python3 $P source --src $n --coord-host $COORD --coord-port $PORT --frames $DIR/${SEQS[$i]} --fps $FPS --duration $DURB --start $((SEED*97)) --t0-ms $T0 --shifts-ms $Z ${SX//@N/$N} --out /tmp/run_out > /tmp/src_$n.log 2>&1 < /dev/null &"; i=$((i+1)); done
  wait $CPID; sleep 2
  for n in $NODES; do
    ssh -n $n "pkill -f '[f]rame_chain.py (agent|source)'; pkill -f '[w]hole_frame.py (agent|source)'"
    scp -q "$n:/tmp/run_out/*" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/agent_$n.log" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/src_$n.log" "$RUN/" 2>/dev/null
    ssh -n $n "rm -rf /tmp/run_out; rm -f /tmp/src_$n.log /tmp/agent_$n.log"; done
  echo "done: $RUN (agents $(grep -c '^agent ' "$RUN/coord.log")/$K, frames $(($(wc -l < "$RUN/frames_coord.csv")-1)), smallest margin $(cat "$RUN"/src_*.log | sed -n 's/.*margin before the first frame \(-\?[0-9]*\) ms/\1/p' | sort -n | head -1) ms)"
  [[ $(grep -c '^agent ' "$RUN/coord.log") -eq $K ]] || echo "WARNING: $RUN has missing agents"
  grep -q "margin before the first frame -" "$RUN"/src_*.log && echo "WARNING: a source of $RUN started late"
  if grep -l "Traceback" "$RUN"/*.log 2>/dev/null; then echo "WARNING: program error in $RUN"; fi; }

L="--policy proposed --gamma 0 --probe-s 1 --s-clip-ms 60 --deadline-ms 60"
M=(ready_tiles live_tiles whole_prep4)
for s in $SEEDS; do for j in 0 1 2; do m=${M[$(((j+s)%3))]}
  case $m in
    ready_tiles)     run $OUT/${m}_s$s frame_chain.py tiles16 $s "" "" $L;;
    live_tiles)      run $OUT/${m}_s$s frame_chain.py frames $s "" "--live @N" $L;;
    whole_prep4) run $OUT/${m}_s$s whole_frame.py frames $s "--engines $ENG --prep-threads 4" "" $L --s0-ms $S0S --by-size --s0-sizes $S0SZ;;
  esac; done; done
python3 analyze_live.py $OUT
