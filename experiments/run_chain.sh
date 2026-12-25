#!/usr/bin/env bash
cd ${WORK:-/home/jetson/item1} || exit 1
NODES="nx1 nx2 nx3 nx4 nano1"; NX="nx1 nx2 nx3 nx4"; W=$PWD; COORD=${COORD:-nx1}; PORT=5600
SRC=(nx2 nx3 nx4 nano1); SEQS=(MOT20-01 MOT20-02 MOT20-03 MOT20-05)
BW_MBPS=900; LAT_MS=0.3; [[ -f bench/link.env ]] && source bench/link.env
DURB=${DURB:-120}; WARMUP=${WARMUP:-15}

run () {
  local RUN=$1 DUR=$2 FPS=$3 SEED=$4 SX=$5 n i=0; shift 5
  if grep -q "finished" "$RUN/coord.log" 2>/dev/null; then echo "skipped (exists): $RUN"; return; fi
  mkdir -p "$RUN"
  python3 frame_chain.py coordinator --port $PORT --sources 4 --bw-mbps $BW_MBPS --lat-ms $LAT_MS --isolate --out "$RUN" --max-s $((DUR+60)) "$@" > "$RUN/coord.log" 2>&1 &
  local CPID=$!; sleep 1
  for n in $NODES; do ssh -n $n "cd $W || exit 1; rm -rf /tmp/run_out; setsid nohup python3 frame_chain.py agent --node $n --coord-host $COORD --coord-port $PORT --seed $SEED ${MOCK:-} > /tmp/agent_$n.log 2>&1 < /dev/null &"; done
  sleep $WARMUP
  for n in "${SRC[@]}"; do
    ssh -n $n "cd $W || exit 1; setsid nohup python3 frame_chain.py source --src $n --coord-host $COORD --coord-port $PORT --frames tiles/${SEQS[$i]} --fps $FPS --duration $DUR --start $((SEED*97)) $SX --out /tmp/run_out > /tmp/src_$n.log 2>&1 < /dev/null &"; i=$((i+1)); done
  wait $CPID; sleep 2
  for n in $NODES; do
    ssh -n $n "pkill -f '[f]rame_chain.py (agent|source)'"
    scp -q "$n:/tmp/run_out/*" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/agent_$n.log" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/src_$n.log" "$RUN/" 2>/dev/null; done
  echo "done: $RUN (agents $(grep -c '^agent ' "$RUN/coord.log")/5, frames $(($(wc -l < "$RUN/frames_coord.csv")-1)), tiles $(($(wc -l < "$RUN/tiles.csv")-1)))"
  if grep -l "Traceback" "$RUN"/*.log 2>/dev/null; then echo "WARNING: program error in $RUN"; fi; }
FINAL="--policy proposed --gamma 0 --probe-s 1 --s-clip-ms 100"

i=0; PIDS=()
for n in "${SRC[@]}"; do q=${SEQS[$i]}; i=$((i+1))
  ssh -n $n "cd $W && if [ -s tiles/$q.txt ]; then cat tiles/$q.txt; else mkdir -p tiles && python3 frame_chain.py prep --frames frames/$q --out tiles/$q --jobs 4 > tiles/$q.tmp && mv tiles/$q.tmp tiles/$q.txt && cat tiles/$q.txt; fi" & PIDS+=($!); done
for p in "${PIDS[@]}"; do wait $p || exit 1; done
mkdir -p runs_e09
i=0; for n in "${SRC[@]}"; do ssh -n $n "cd $W && python3 frame_chain.py measure --frames frames/${SEQS[$i]} --out /tmp/preparation.json" && scp -q $n:/tmp/preparation.json runs_e09/preparation_$n.json; i=$((i+1)); done

run runs_e09/accuracy 400 2 0 "--step 10 --once" $FINAL --deadline-ms 1000000 --save-dets
run runs_e09/calibration ${DURK:-60} 3 1 "" $FINAL --deadline-ms 100
if [[ ! -s runs_e09/bound.json ]]; then python3 - <<'P'
import csv, json, statistics as st, collections, time
s = collections.defaultdict(list)
for r in csv.DictReader(open("runs_e09/calibration/tiles.csv")): s[r["node"]].append(float(r["s_ms"]))
m = {k: st.fmean(v) for k, v in sorted(s.items())}; mu = {k: 1000 / v for k, v in m.items()}; L = sum(mu.values()) / 6.5
assert len(m) == 5, "not all nodes worked during calibration"
json.dump(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), s_ms=m, n={k: len(v) for k, v in s.items()}, mu=mu, sum_mu=sum(mu.values()), K=6.5, bound_fps=L,
               source_fps={str(x): round(x * L / 4, 2) for x in (0.5, 0.75, 0.9, 1.1)}), open("runs_e09/bound.json", "w"), indent=1)
P
[[ -s runs_e09/bound.json ]] || { echo "STOP: the bound is not computed"; exit 1; }; chmod a-w runs_e09/bound.json; fi
for s in 1 2 3; do for x in 0.5 0.75 0.9 1.1; do
  f=$(python3 -c "import json; print(json.load(open('runs_e09/bound.json'))['source_fps']['$x'])")
  run runs_e09/round_robin_cap8_x${x}_s$s $DURB $f $s "" --policy round_robin --cap 8 --deadline-ms 100
  run runs_e09/proposed_fin_x${x}_s$s $DURB $f $s "" $FINAL --deadline-ms 100
done; done
