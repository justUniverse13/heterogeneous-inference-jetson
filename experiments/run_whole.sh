#!/usr/bin/env bash
cd ${WORK:-/home/jetson/item1} || exit 1
NODES="nx1 nx2 nx3 nx4 nano1"; NX="nx1 nx2 nx3 nx4"; W=$PWD; COORD=${COORD:-nx1}; PORT=5600
SRC=(nx2 nx3 nx4 nano1); SEQS=(MOT20-01 MOT20-02 MOT20-03 MOT20-05)
BW_MBPS=900; LAT_MS=0.3; [[ -f bench/link.env ]] && source bench/link.env
DURB=${DURB:-120}; WARMUP=${WARMUP:-15}

D16=runs_e16; ENG=engines16; SIZES="1088x1920 896x1184 1088x1664"; TRT=${TRT:-/usr/src/tensorrt/bin/trtexec}
FRAMES_1088x1920="nx2 MOT20-01"; FRAMES_896x1184="nx4 MOT20-03"; FRAMES_1088x1664="nano1 MOT20-05"

run () {
  local RUN=$1 P=$2 DUR=$3 FPS=$4 SEED=$5 AG=$6 AX=$7 SX=$8 n i=0 k K DIR; shift 8
  if grep -q "finished" "$RUN/coord.log" 2>/dev/null; then echo "skipped (exists): $RUN"; return; fi
  [[ $P == frame_chain.py ]] && DIR=tiles || DIR=frames
  mkdir -p "$RUN"; K=$(wc -w <<< "$AG")
  python3 $P coordinator --port $PORT --sources 4 --bw-mbps $BW_MBPS --lat-ms $LAT_MS --isolate --out "$RUN" --max-s $((DUR+240)) "$@" > "$RUN/coord.log" 2>&1 &
  local CPID=$!; sleep 1
  for n in $AG; do ssh -n $n "cd $W || exit 1; setsid nohup python3 $P agent --node $n --coord-host $COORD --coord-port $PORT --seed $SEED $AX ${MOCK:-} > /tmp/agent_$n.log 2>&1 < /dev/null &"; done
  sleep $WARMUP
  for k in $(seq 1 45); do [[ $(grep -c '^agent ' "$RUN/coord.log") -ge $K ]] && break; sleep 2; done; sleep 2
  for n in $NODES; do ssh -n $n "rm -rf /tmp/run_out; mkdir -p /tmp/run_out"; done
  for n in "${SRC[@]}"; do
    ssh -n $n "cd $W || exit 1; setsid nohup python3 $P source --src $n --coord-host $COORD --coord-port $PORT --frames $DIR/${SEQS[$i]} --fps $FPS --duration $DUR --start $((SEED*97)) $SX --out /tmp/run_out > /tmp/src_$n.log 2>&1 < /dev/null &"; i=$((i+1)); done
  wait $CPID; sleep 2
  for n in $NODES; do
    ssh -n $n "pkill -f '[f]rame_chain.py (agent|source)'; pkill -f '[w]hole_frame.py (agent|source)'"
    scp -q "$n:/tmp/run_out/*" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/agent_$n.log" "$RUN/" 2>/dev/null; scp -q "$n:/tmp/src_$n.log" "$RUN/" 2>/dev/null
    ssh -n $n "rm -rf /tmp/run_out; rm -f /tmp/src_$n.log /tmp/agent_$n.log"; done
  echo "done: $RUN (agents $(grep -c '^agent ' "$RUN/coord.log")/$K, frames $(($(wc -l < "$RUN/frames_coord.csv")-1)))"
  [[ $(grep -c '^agent ' "$RUN/coord.log") -eq $K ]] || echo "WARNING: $RUN has missing agents"
  if grep -l "Traceback" "$RUN"/*.log 2>/dev/null; then echo "WARNING: program error in $RUN"; fi; }

g () { python3 -c "import json; v=json.load(open('$D16/bounds.json'))['after_timing']['$1']; print(*v) if isinstance(v,list) else print(v)"; }

mkdir -p $D16/timing
python3 whole_frame_bounds.py before
for n in $NODES; do ssh -n $n "cd $W; mkdir -p $ENG; for k in $SIZES; do
  [ -s $ENG/yolov8s_\$k.engine ] || { $TRT --onnx=onnx16/yolov8s_\$k.onnx --fp16 --skipInference --saveEngine=$ENG/tmp.engine > $ENG/trtexec_\$k.txt 2>&1 && mv $ENG/tmp.engine $ENG/yolov8s_\$k.engine; }
  [ -s $ENG/yolov8s_\$k.engine ] || echo no engine: $n \$k; done" & PB+=($!); done; wait "${PB[@]}"
for k in $SIZES; do v=FRAMES_$k; read -r h q <<< "${!v}"
  [[ -s /tmp/frames_$k.tar ]] || ssh -n $h "cd $W/frames/$q && ls *.jpg | head -100 | tar cf - -T -" > /tmp/frames_$k.tar
  for n in $NODES; do ssh $n "mkdir -p /tmp/frames16/$k && tar xf - -C /tmp/frames16/$k" < /tmp/frames_$k.tar; done
  PA=(); for n in $NODES; do [[ -s $D16/timing/${n}_$k.json ]] && continue
    ssh -n $n "cd $W && [ -s $ENG/yolov8s_$k.engine ] && python3 whole_frame.py timing --node $n --input-size $k --engines $ENG --frames /tmp/frames16/$k --out /tmp/timing_$k.json  > /tmp/timing_$k.log 2>&1; r=\$?; [ \$r = 0 ] || { echo WARNING: $n $k code \$r; tail -3 /tmp/timing_$k.log; }" & PA+=($!); done; [[ ${#PA[@]} -gt 0 ]] && wait "${PA[@]}"
  for n in $NODES; do [[ -s $D16/timing/${n}_$k.json ]] || scp -q $n:/tmp/timing_$k.json $D16/timing/${n}_$k.json 2>/dev/null; done; done
python3 whole_frame_bounds.py after && chmod a-w $D16/bounds.json
VZ=$(g nodes); FP=($(g source_fps)); S0=$(g s0_ms); S0Z=$(g s0_sizes)
FINAL="--policy proposed --gamma 0 --probe-s 1"
run $D16/accuracy whole_frame.py 400 2 0 "$VZ" "--engines $ENG" "--step 10 --once" $FINAL --s0-ms $S0 --deadline-ms 1000000 --save-dets
run_one () {
  local R=$D16/$1_x$2_D$3_s$4 f=${FP[$2]}
  case $1 in
    tiles)     run $R frame_chain.py $DURB $f $4 "$NODES" "" "" $FINAL --s-clip-ms $3 --deadline-ms $3;;
    whole)        run $R whole_frame.py $DURB $f $4 "$VZ" "--engines $ENG" "" $FINAL --s-clip-ms $3 --deadline-ms $3 --s0-ms $S0;;
    whole_by_size) run $R whole_frame.py $DURB $f $4 "$VZ" "--engines $ENG" "" $FINAL --s-clip-ms $3 --deadline-ms $3 --s0-ms $S0 --by-size --s0-sizes $S0Z;;
  esac; }
for s in 1 2 3; do
  case $s in 1) PR="tiles whole whole_by_size";; 2) PR="whole whole_by_size tiles";; 3) PR="whole_by_size tiles whole";; esac
  for u in "0 100" "0 80" "0 60" "1 100" "2 100" "3 100"; do read -r x D <<< "$u"; for m in $PR; do run_one $m $x $D $s; done; done
done
