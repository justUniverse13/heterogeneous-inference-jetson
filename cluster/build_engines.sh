#!/usr/bin/env bash
cd ~/item1
TRT=/usr/src/tensorrt/bin/trtexec
for s in 640 320; do
  out=yolov8s_${s}.engine
  echo "== build $out $(date -Is)"
  $TRT --onnx=models/yolov8s_${s}.onnx --fp16 --saveEngine=$out --skipInference > build_${s}.log 2>&1 \
    && echo "ok $out" || { echo "FAIL $out"; tail -20 build_${s}.log; }
done
cp -f yolov8s_640.engine yolov8s.engine
echo "== trtexec timing (640, FP16) $(date -Is)"
$TRT --loadEngine=yolov8s_640.engine --warmUp=2000 --iterations=1000 > trtexec_640_$(hostname).txt 2>&1
grep -E "Throughput|Latency: min|GPU Compute Time: min" trtexec_640_$(hostname).txt
echo "== python trt_runner (640)"; python3 trt_runner.py yolov8s_640.engine 2>&1 | tail -3
echo "== python trt_runner (320)"; python3 trt_runner.py yolov8s_320.engine 2>&1 | tail -3
sha256sum yolov8s_640.engine yolov8s_320.engine
echo "== BUILD DONE $(date -Is)"
