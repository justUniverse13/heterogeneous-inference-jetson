#!/usr/bin/env bash
set -u
cd ~/item1
A=nx1; B=nx2; CUTS=${CUTS:-"4 9 12 19 21"}; REPS=${REPS:-3}; PORT=6100
TRT=/usr/src/tensorrt/bin/trtexec
mkdir -p split_runs
echo "$(date -Is) split: start"
for n in $A $B; do ssh "$n" "sudo jetson_clocks" && echo "jetson_clocks ok: $n"; done
scp -q nx2:item1/frames/MOT20-01/000001.jpg frame.jpg && scp -q frame.jpg $B:item1/frame.jpg
scp -q split_inference.py $B:item1/
count_tensors () { python3 -c "import json,sys; print(len(json.load(open('split/split_meta.json'))['cuts']['$1']['tensors']))"; }
io_formats () { python3 -c "print(','.join(['fp16:chw']*$1))"; }
build () {
  ssh "$1" "cd ~/item1 && [ -f $3 ] || $TRT --onnx=$2 --fp16 $4 --saveEngine=$3 --skipInference > build_$3.log 2>&1; ls -la $3 2>&1 | tail -1"
}
for k in $CUTS; do
  m=$(count_tensors $k); F=$(io_formats $m)
  build $A split/yolov8s_k${k}_pre.onnx pre_k$k.engine "--outputIOFormats=$F" &
  build $B split/yolov8s_k${k}_suf.onnx suf_k$k.engine "--inputIOFormats=$F" &
  wait
done
echo "$(date -Is) split: engines built"
start_suffix_node () { ssh -n $B "cd ~/item1 || exit 1; setsid nohup python3 split_inference.py b --engine $1 --full yolov8s_640.engine --port $PORT > /tmp/splitB.log 2>&1 < /dev/null &"; sleep 6; }
for k in $CUTS; do
  start_suffix_node suf_k$k.engine
  python3 split_inference.py a --engine pre_k$k.engine --full yolov8s_640.engine --peer $B --port $PORT --mode verify --out split_runs/verify_k$k.json | tail -1
done
for r in $(seq 1 $REPS); do
  python3 split_inference.py single --engine yolov8s_640.engine --out split_runs/single_nx1_r$r.json | tail -1
  ssh $B "cd ~/item1 && python3 split_inference.py single --engine yolov8s_640.engine --image frame.jpg --out /tmp/single_nx2_r$r.json >/dev/null 2>&1" && scp -q $B:/tmp/single_nx2_r$r.json split_runs/
  start_suffix_node yolov8s_640.engine
  python3 split_inference.py dp --engine yolov8s_640.engine --peer $B --port $PORT --out split_runs/dp_r$r.json | tail -1
  for k in $CUTS; do
    for mode in serial overlap; do
      start_suffix_node suf_k$k.engine
      python3 split_inference.py a --engine pre_k$k.engine --peer $B --port $PORT --mode $mode --out split_runs/split_k${k}_${mode}_r$r.json | tail -1
      sleep 2
    done
  done
done
cp split/split_meta.json split_runs/
echo "$(date -Is) SPLIT FINISHED"; touch SPLIT_DONE
