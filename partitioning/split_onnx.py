import json, re, sys
from pathlib import Path
import numpy as np
import onnx
from onnx import shape_inference, utils

src = Path(sys.argv[1])
outd = Path(sys.argv[2])
outd.mkdir(parents=True, exist_ok=True)
cuts = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [4, 9, 12, 19, 21]
m = shape_inference.infer_shapes(onnx.load(str(src)))
g = m.graph
inp = g.input[0].name
outname = g.output[0].name
shape = {}
for vi in list(g.value_info) + list(g.input) + list(g.output):
    shape[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
producer = {}
layer = {}
for i, n in enumerate(g.node):
    r = re.match("^/model\\.(\\d+)/", n.name or "")
    if r:
        k = int(r.group(1))
    else:
        ks = [layer[producer[t]] for t in n.input if t in producer]
        k = max(ks) if ks else 0
    layer[i] = k
    for o in n.output:
        producer[o] = i
consumers = {}
for i, n in enumerate(g.node):
    for t in n.input:
        consumers.setdefault(t, []).append(i)
nlayers = max(layer.values())
meta = {"source": src.name, "input": inp, "output": outname, "n_layers": nlayers + 1, "cuts": {}}
for k in range(0, nlayers):
    cross = []
    for t, i in producer.items():
        if layer[i] <= k and any((layer[c] > k for c in consumers.get(t, []))):
            cross.append(t)
    cross.sort(key=lambda t: (layer[producer[t]], t))
    items = [{
        "name": t, "shape": shape.get(t), "layer": layer[producer[t]],
        "bytes_fp16": int(np.prod(shape[t])) * 2 if shape.get(t) else None
    } for t in cross]
    meta["cuts"][k] = {
        "tensors": items, "bytes_fp16": sum((x["bytes_fp16"] or 0 for x in items)),
        "bytes_last_only_fp16": sum((x["bytes_fp16"] or 0 for x in items if x["layer"] == k))
    }
for k in cuts:
    names = [x["name"] for x in meta["cuts"][k]["tensors"]]
    pre = outd / f"yolov8s_k{k}_pre.onnx"
    suf = outd / f"yolov8s_k{k}_suf.onnx"
    utils.extract_model(str(src), str(pre), [inp], names)
    utils.extract_model(str(src), str(suf), names, [outname])
    print(f"k={k}: {len(names)} tensors, {meta['cuts'][k]['bytes_fp16'] / 1024:.0f} KiB FP16",
          flush=True)
try:
    import onnxruntime as ort

    x = np.random.RandomState(0).rand(1, 3, 640, 640).astype(np.float32)
    full = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None,
                                                                                  {inp: x})[0]
    for k in cuts:
        pre = ort.InferenceSession(str(outd / f"yolov8s_k{k}_pre.onnx"), providers=[
            "CPUExecutionProvider"
        ])
        suf = ort.InferenceSession(str(outd / f"yolov8s_k{k}_suf.onnx"), providers=[
            "CPUExecutionProvider"
        ])
        mids = pre.run(None, {inp: x})
        feed = {o.name: v for o, v in zip(pre.get_outputs(), mids)}
        y = suf.run(None, feed)[0]
        meta["cuts"][k]["ort_maxdiff"] = float(np.abs(y - full).max())
        print(f"k={k}: onnxruntime max|split - full| = {meta['cuts'][k]['ort_maxdiff']:.2e}",
              flush=True)
except ImportError:
    print("onnxruntime is missing: split_inference.py performs the check on Jetson", flush=True)
(outd / "split_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
print("OK", outd / "split_meta.json")
