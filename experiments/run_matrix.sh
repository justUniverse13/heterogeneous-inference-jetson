#!/usr/bin/env bash
set -euo pipefail

NODES=(nx1 nx2 nx3 nx4 nano1)
COORD=${COORD:-nx1}
STANDBY=${STANDBY:-nx2}
FOG=nx1
SOURCES=(nx2 nx3 nx4 nano1)
SEQS=(MOT20-01 MOT20-02 MOT20-03 MOT20-05)
WORK=${WORK:-/home/jetson/item1}
PORT=5600
FPS=${FPS:-25}
DUR=${DUR:-120}
SEEDS=(${SEEDS_STR:-1 2 3 4 5})
S3=(${SEEDS_STR:-1 2 3})
THETAS=(${THETAS_STR:-0.5 0.6 0.7})
MREF=${MREF:-0.05}
DEADLINE=${DEADLINE:-100}
AGENT_EXTRA=${AGENT_EXTRA:-}
PHASE=${PHASE:-main}
BW_MBPS=900; LAT_MS=0.3
[[ -f $WORK/bench/link.env ]] && source $WORK/bench/link.env

STAMP=$(date +%Y%m%d_%H%M%S)
ROOT=${ROOT:-$WORK/runs_$STAMP}
mkdir -p "$ROOT/env/$STAMP"
for n in "${NODES[@]}"; do
  ssh -o ConnectTimeout=10 "$n" "cd $WORK && bash env_snapshot.sh /tmp/env_$STAMP" && scp -q "$n:/tmp/env_$STAMP/*" "$ROOT/env/$STAMP/" \
    || { echo "node $n is unavailable, stopping"; exit 1; }
done
[[ -f "$ROOT/code_version.txt" ]] || sha256sum "$WORK/cluster.py" "$WORK/run_matrix.sh" "$WORK/node_control.sh" > "$ROOT/code_version.txt" 2>/dev/null || true
echo "$(date -Is) PHASE=$PHASE FPS=$FPS BGARGS=${BGARGS:-} KILL=${KILL_NODE:-}@${KILL_AT:-} DUR=$DUR BW_MBPS=$BW_MBPS LAT_MS=$LAT_MS MREF=$MREF THETAS=${THETAS[*]}" >> "$ROOT/phases.log"

run_one () {
  local POL=$1 FIL=$2 SEED=$3 WK=$4 TH=${5:-0.5}
  local TAG=""; [[ "$FIL" != "none" ]] && TAG="_th$TH"
  local RUN=$ROOT/${POL}${RUNTAG:-}_${FIL}${TAG}_w${WK//,/-}_s${SEED}
  if [[ -f "$RUN/coord.log" ]] && grep -q "finished" "$RUN/coord.log" 2>/dev/null; then echo "skipped (exists): $RUN"; return; fi
  mkdir -p "$RUN"
  local WARG=""; [[ "$WK" != "all" ]] && WARG="--workers $WK"
  python3 $WORK/cluster.py coordinator --port $PORT --policy "$POL" --fog $FOG $WARG ${COORD_EXTRA:-} \
      --sources ${#SOURCES[@]} --deadline-ms $DEADLINE --bw-mbps $BW_MBPS --lat-ms $LAT_MS --out "$RUN" --max-s $((DUR+60)) > "$RUN/coord.log" 2>&1 &
  local CPID=$!; sleep 1
  local i=0
  for n in "${NODES[@]}"; do
    ssh -n "$n" "cd $WORK || exit 1; setsid nohup python3 cluster.py agent --node $n --coord-host $COORD --coord-port $PORT --seed $SEED $AGENT_EXTRA > /tmp/agent_$n.log 2>&1 < /dev/null &"
    ssh -n "$n" "cd $WORK || exit 1; setsid nohup python3 cluster.py bgload --node-index $i --seed $SEED --duration $((DUR+20)) --out /tmp/run_out ${BGARGS:-} > /tmp/bg_$n.log 2>&1 < /dev/null &"
    i=$((i+1))
  done
  sleep 15
  i=0
  for n in "${SOURCES[@]}"; do
    local SEQ=${SEQS[$i]} P=1.0
    if [[ "$FIL" == "uniform" ]]; then
      P=$(awk -v s="$n" '$1==s{print $2}' "$ROOT/puni_theta$TH.txt")
      [[ -z "$P" ]] && { echo "no p for $n in puni_theta$TH.txt"; exit 1; }
    fi
    ssh -n "$n" "cd $WORK || exit 1; setsid nohup python3 cluster.py source --src $n --coord-host $COORD --coord-port $PORT \
        --frames frames/$SEQ --fps $FPS --duration $DUR --start $((SEED*97)) --filter $FIL --p $P \
        --theta $TH --m-ref $MREF --obj-engine yolov8s_320.engine --out /tmp/run_out > /tmp/src_$n.log 2>&1 < /dev/null &"
    i=$((i+1))
  done
  if [[ -n "${EVENT:-}" ]]; then
    ( sleep ${EVENT_AT:-60}; echo "$(date -Is) t_ms=$(date +%s%3N) $EVENT" > "$RUN/event.txt"; $EVENT ) >> "$RUN/event.log" 2>&1 &
  fi
  if [[ -n "${KILL_NODE:-}" ]]; then
    ( sleep ${KILL_AT:-60}; ssh -n "$KILL_NODE" "pkill -f 'cluster.py agent'"; echo "$(date -Is) agent stopped $KILL_NODE" >> "$RUN/kill.log" ) &
  fi
  wait $CPID || true
  sleep 3
  for n in "${NODES[@]}"; do
    ssh "$n" "pkill -f 'cluster.py (agent|bgload|source)' || true"
    scp -q "$n:/tmp/run_out/*" "$RUN/" 2>/dev/null || true
    scp -q "$n:/tmp/agent_$n.log" "$n:/tmp/src_$n.log" "$RUN/" 2>/dev/null || true
    ssh "$n" "rm -rf /tmp/run_out"
  done
  local NA; NA=$(grep -c "^agent " "$RUN/coord.log" || true)
  local NF; NF=$(tail -n +2 "$RUN/frames_coord.csv" 2>/dev/null | wc -l)
  echo "done: $RUN  (agents ${NA}/${#NODES[@]}, frames processed ${NF})"
  [[ "$NA" -lt ${#NODES[@]} || "$NF" -le 0 ]] && echo "$(date -Is) WARNING $RUN agents=$NA frames=$NF" >> "$ROOT/warnings.log"
  return 0
}

run_cfail () {
  local SEED=$1 SB=$2 POL=${3:-proposed}
  local RUN=$ROOT/cfail_${POL}${RUNTAG:-}_sb${SB}_s${SEED}
  if [[ -f "$RUN/done.txt" ]]; then echo "skipped (exists): $RUN"; return; fi
  mkdir -p "$RUN/c1"
  local HOSTS=$COORD; [[ "$SB" == 1 ]] && HOSTS=$COORD,$STANDBY
  local CPID=""
  if [[ "${REMOTE_COORD:-0}" == 1 ]]; then
    ssh -n "$COORD" "cd $WORK || exit 1; rm -rf c1_tmp; mkdir -p c1_tmp; setsid nohup python3 cluster.py coordinator --port $PORT --policy $POL --fog $FOG ${COORD_EXTRA:-} \
        --sources ${#SOURCES[@]} --deadline-ms $DEADLINE --bw-mbps $BW_MBPS --lat-ms $LAT_MS --out c1_tmp --max-s $((DUR+60)) --reconnectable > c1_tmp/coord.log 2>&1 < /dev/null &"
  else
    python3 $WORK/cluster.py coordinator --port $PORT --policy $POL --fog $FOG ${COORD_EXTRA:-} \
        --sources ${#SOURCES[@]} --deadline-ms $DEADLINE --bw-mbps $BW_MBPS --lat-ms $LAT_MS --out "$RUN/c1" --max-s $((DUR+60)) --reconnectable > "$RUN/coord.log" 2>&1 &
    CPID=$!
  fi
  if [[ "$SB" == 1 ]]; then
    ssh -n "$STANDBY" "cd $WORK || exit 1; mkdir -p /tmp/run_out/c2; setsid nohup python3 cluster.py coordinator --port $PORT --policy $POL --fog $FOG \
        --sources ${#SOURCES[@]} --deadline-ms $DEADLINE --bw-mbps $BW_MBPS --lat-ms $LAT_MS --out /tmp/run_out/c2 --max-s $((DUR+90)) --reconnectable ${COORD_EXTRA:-} ${STANDBY_EXTRA:-} > /tmp/coord2.log 2>&1 < /dev/null &"
  fi
  sleep 1
  local i=0
  for n in "${NODES[@]}"; do
    ssh -n "$n" "cd $WORK || exit 1; setsid nohup python3 cluster.py agent --node $n --coord-host $COORD --coord-hosts $HOSTS --coord-port $PORT --seed $SEED $AGENT_EXTRA > /tmp/agent_$n.log 2>&1 < /dev/null &"
    ssh -n "$n" "cd $WORK || exit 1; setsid nohup python3 cluster.py bgload --node-index $i --seed $SEED --duration $((DUR+20)) --out /tmp/run_out ${BGARGS:-} > /tmp/bg_$n.log 2>&1 < /dev/null &"
    i=$((i+1))
  done
  sleep 15
  i=0
  for n in "${SOURCES[@]}"; do
    local SEQ=${SEQS[$i]}
    ssh -n "$n" "cd $WORK || exit 1; setsid nohup python3 cluster.py source --src $n --coord-host $COORD --coord-hosts $HOSTS --coord-port $PORT \
        --frames frames/$SEQ --fps $FPS --duration $DUR --start $((SEED*97)) --filter none --out /tmp/run_out > /tmp/src_$n.log 2>&1 < /dev/null &"
    i=$((i+1))
  done
  sleep ${KILL_AT:-60}
  if [[ -n "${EVENT:-}" ]]; then
    echo "$(date -Is) t_ms=$(date +%s%3N) $EVENT" > "$RUN/event.txt"; $EVENT >> "$RUN/event.log" 2>&1 &
  else
    kill -STOP $CPID || echo "WARNING: coordinator is not running, see coord.log"
    echo "$(date -Is) t_ms=$(date +%s%3N) coordinator $COORD stopped (SIGSTOP)" > "$RUN/kill.log"
  fi
  sleep $((DUR - ${KILL_AT:-60} + 15))
  if [[ "$SB" == 1 && -n "${EVENT:-}" ]]; then
    ssh "$STANDBY" "pkill -f '[c]luster.py coordinator'" || true; sleep 1
  elif [[ "$SB" == 1 ]]; then
    for _ in $(seq 1 60); do ssh "$STANDBY" "pgrep -f '[c]luster.py coordinator' >/dev/null" || break; sleep 2; done
  fi
  [[ -n "$CPID" ]] && { kill -9 $CPID 2>/dev/null || true; }
  sleep 2
  for n in "${NODES[@]}"; do
    ssh -o ConnectTimeout=5 "$n" "pkill -f 'cluster.py (agent|bgload|source|coordinator)' || true" || { echo "node $n does not respond, logs are not collected"; continue; }
    scp -q -r "$n:/tmp/run_out/*" "$RUN/" 2>/dev/null || true
    scp -q "$n:/tmp/agent_$n.log" "$n:/tmp/src_$n.log" "$RUN/" 2>/dev/null || true
    ssh "$n" "rm -rf /tmp/run_out" || true
  done
  [[ "$SB" == 1 ]] && { scp -q "$STANDBY:/tmp/coord2.log" "$RUN/" 2>/dev/null || true; }
  date -Is > "$RUN/done.txt"
  echo "done: $RUN  (frames in c1: $(tail -n +2 $RUN/c1/frames_coord.csv 2>/dev/null | wc -l), in c2: $(tail -n +2 $RUN/c2/frames_coord.csv 2>/dev/null | wc -l))"
}

ev_pause () { ssh -n "$1" "bash $WORK/node_control.sh pause $2"; }
ev_kill ()  { ssh -n "$1" "pkill -f '[c]luster.py agent'"; }
ev_reset () { ssh -n -o ConnectTimeout=5 "$1" "echo b | sudo -n tee /proc/sysrq-trigger > /dev/null" || true; }
ev_drop ()  { ssh -n "$1" "nohup bash $WORK/node_control.sh drop $2 > /tmp/drop.log 2>&1 &"; }
ev_slow ()  { local s=$1 f=$2 n; shift 2
  for n in "$@"; do ssh -n "$n" "bash $WORK/node_control.sh cpu $f" & done; wait
  sleep "$s"; for n in "$@"; do ssh -n "$n" "bash $WORK/node_control.sh cpu-restore" & done; wait; }

CAPS32="--caps nx1=3,nx2=3,nx3=3,nx4=3,nano1=2"
CAPSD="--caps $(awk -v D=$DEADLINE 'BEGIN{split("nx1 24.6 nx2 25.8 nx3 25.1 nx4 24.3 nano1 33.8",a," "); for(i=1;i<10;i+=2){c=int((D-4.2)/a[i+1]); printf "%s%s=%d",(i>1?",":""),a[i],(c<1?1:c)}}')"
FINAL="--gamma 0 --probe-s 1 --s-clip-ms ${SCLIP:-$DEADLINE}"
ISO=""; [[ "${ISOLATE:-1}" == 1 ]] && ISO="--isolate"
ef4 ()   { RUNTAG=_cap4  COORD_EXTRA="--cap 4 ${NETARG:-}"  run_one earliest_finish none $1 ${2:-all}; }
ef3 ()   { RUNTAG=_cap3  COORD_EXTRA="--cap 3 ${NETARG:-}"  run_one earliest_finish none $1 ${2:-all}; }
ef32 ()  { RUNTAG=_cap32 COORD_EXTRA="$CAPS32 ${NETARG:-}"  run_one earliest_finish none $1 ${2:-all}; }
efd ()   { RUNTAG=_capD  COORD_EXTRA="$CAPSD ${NETARG:-}"   run_one earliest_finish none $1 ${2:-all}; }
old ()   { RUNTAG=_g0    COORD_EXTRA="--gamma 0 ${NETARG:-}" run_one proposed none $1 ${2:-all}; }
fin ()   { RUNTAG=_fin   COORD_EXTRA="$FINAL ${NETARG:-}"   run_one proposed none $1 ${2:-all}; }
finage () { RUNTAG=_finage COORD_EXTRA="$FINAL --age ${NETARG:-}" run_one proposed none $1 ${2:-all}; }

phase_policies () { for s in "${SEEDS[@]}"; do for pol in rigid least_loaded earliest_finish proposed; do run_one $pol none $s all; done; done; }
phase_filter_ours () { for th in "${THETAS[@]}"; do for s in "${SEEDS[@]}"; do run_one proposed ours $s all $th; done; done; }
phase_filter_uniform () {
  for th in "${THETAS[@]}"; do
    [[ -f "$ROOT/puni_theta$th.txt" ]] || { echo "Run first: python3 $WORK/uniform_share.py $ROOT"; exit 1; }
    for s in "${SEEDS[@]}"; do run_one proposed uniform $s all $th; done
  done
}
phase_scaling () { for s in "${SEEDS[@]}"; do for wk in nx1 nx1,nx2 nx1,nx2,nx3 nx1,nx2,nx3,nx4 nx1,nx2,nx3,nx4,nano1; do run_one proposed none $s $wk; done; done; }
phase_homog () { for s in "${SEEDS[@]}"; do for pol in rigid least_loaded earliest_finish proposed; do run_one $pol none $s nx1,nx2,nx3; done; done; }

case "$PHASE" in
  smoke)          run_one proposed none 1 all; run_one proposed ours 1 all 0.6 ;;
  policies)       phase_policies ;;
  filter_ours)    phase_filter_ours ;;
  filter_uniform) phase_filter_uniform ;;
  scaling)        phase_scaling ;;
  homog)          phase_homog ;;
  main)           phase_policies; phase_filter_ours; phase_scaling; phase_homog ;;
  nofilter)       phase_policies; phase_scaling; phase_homog ;;
  stress_ov)      for s in "${SEEDS[@]}"; do for wk in nx1 nx1,nx2; do for pol in earliest_finish proposed least_loaded; do run_one $pol none $s $wk; done; done; done ;;
  sweep)          for s in "${SEEDS[@]}"; do
                    for pol in round_robin least_outstanding earliest_finish; do RUNTAG=_cap4 COORD_EXTRA="--cap 4" run_one $pol none $s all; done
                    RUNTAG=_g0 COORD_EXTRA="--gamma 0" run_one proposed none $s all
                    run_one proposed none $s all
                  done ;;
  cfail)          for s in "${SEEDS[@]}"; do run_cfail $s 1; done; for s in 1 2 3; do run_cfail $s 0; done ;;
  sat)            for s in 1 2 3; do for pol in round_robin earliest_finish; do RUNTAG=_cap8 COORD_EXTRA="--cap 8" run_one $pol none $s all; done; done ;;
  kill)           for s in "${SEEDS[@]}"; do
                    RUNTAG=_cap4 COORD_EXTRA="--cap 4" run_one earliest_finish none $s all
                    run_one proposed none $s all
                  done ;;
  stress_bg)      for s in "${SEEDS[@]}"; do for pol in earliest_finish proposed; do run_one $pol none $s all; done; done ;;
  e03)
         for s in "${S3[@]}"; do old $s; RUNTAG=_probe COORD_EXTRA="--gamma 0 --probe-s 1" run_one proposed none $s all; fin $s; ef32 $s; done ;;
  e04)   for s in "${SEEDS[@]}"; do ef4 $s; ef3 $s; ef32 $s; old $s; fin $s; finage $s; done ;;
  e05)
         for s in "${SEEDS[@]}"; do ef4 $s; ef32 $s; fin $s; done ;;
  e06)   for s in "${SEEDS[@]}"; do
           RUNTAG=_fin COORD_EXTRA="$FINAL" STANDBY_EXTRA="--primary $COORD" run_cfail $s 1 proposed
           [[ "${WITH_EF:-0}" == 1 ]] && RUNTAG=_cap32 COORD_EXTRA="$CAPS32" STANDBY_EXTRA="--primary $COORD" run_cfail $s 1 earliest_finish
         done; true ;;
  e07d)
         echo "limits by (2.23) for D=$DEADLINE: $CAPSD"
         for s in "${SEEDS[@]}"; do ef32 $s; efd $s; fin $s; done ;;
  e07s)
         for s in "${SEEDS[@]}"; do ef4 $s; ef32 $s; fin $s; done ;;
  e08)
         for s in "${S3[@]}"; do
           g=""; t=_noguard; [[ "${GUARD:-1}" == 1 ]] && { g="--primary $COORD"; t=_guard; }
           [[ "${ISOLATE:-1}" == 1 ]] || t=${t}_noiso
           RUNTAG=$t COORD_EXTRA="$FINAL $ISO" STANDBY_EXTRA="$g" run_cfail $s 1 proposed
         done ;;
  e10)
         X="$ISO ${PACE:+--pace $PACE}"
         for s in "${S3[@]}"; do
           RUNTAG=_cap8     COORD_EXTRA="--cap 8 $X" run_one round_robin none $s all
           RUNTAG=_cap8_nonet COORD_EXTRA="--cap 8 $X" run_one earliest_finish none $s all
           RUNTAG=_cap8_net COORD_EXTRA="--cap 8 $X --net $NET" run_one earliest_finish none $s all
           RUNTAG=_cap8_wn2 COORD_EXTRA="--cap 8 $X --net $NET --w-n 2" run_one earliest_finish none $s all
           RUNTAG=_fin_net  COORD_EXTRA="$FINAL $X --net $NET" run_one proposed none $s all
         done ;;
  e12a)  for s in "${S3[@]}"; do RUNTAG=_cap8 COORD_EXTRA="--cap 8" run_one earliest_finish none $s all; fin $s; done ;;
  e12b)
         for s in "${S3[@]}"; do for r in round_robin earliest_finish; do RUNTAG=_cap8 COORD_EXTRA="--cap 8" run_one $r none $s "$WK"; done; done ;;
  *) echo "unknown phase $PHASE"; exit 1 ;;
esac
echo "Phase $PHASE finished, directory $ROOT"
