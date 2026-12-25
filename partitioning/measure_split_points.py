import argparse
import json
import time
from collections import defaultdict
import torch

KIB = 1024.0
BYTES_PER_MBPS_MS = 125.0

def layer_inputs(module, idx):
    f = getattr(module, "f", -1)
    src = f if isinstance(f, (list, tuple)) else [f]
    return [idx - 1 if s == -1 else s for s in src]

def last_consumers(layers):
    last = [-1] * len(layers)
    for j, m in enumerate(layers):
        for i in layer_inputs(m, j):
            if i >= 0:
                last[i] = max(last[i], j)
    return last

def crossing_bytes(last, sizes):
    n = len(last)
    diff = [0] * (n + 1)
    for i, j in enumerate(last):
        if j > i:
            diff[i] += sizes[i]
            diff[j] -= sizes[i]
    out, total = ([], 0)
    for k in range(n - 1):
        total += diff[k]
        out.append(total)
    return out

def crossing_sets(layers):
    last = last_consumers(layers)
    return {k: [i for i in range(k + 1) if last[i] > k] for k in range(len(layers) - 1)}

def count_tensors(x):
    if torch.is_tensor(x):
        return 1
    return sum(map(count_tensors, x)) if isinstance(x, (list, tuple)) else 0

def self_test():
    class M:
        def __init__(self, f):
            self.f = f

    toy = [M(-1), M(-1), M(-1), M([-1, 0])]
    cs = crossing_sets(toy)
    assert cs[0] == [0], cs
    assert cs[1] == [0, 1], cs
    assert cs[2] == [0, 2], cs
    assert crossing_bytes(last_consumers(toy), [5, 7, 11, 13]) == [5, 12, 16]
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="split_points.json")
    ap.add_argument("--bw-mbps", type=float, default=900.0)
    ap.add_argument("--bw-list", type=float, nargs="*", default=[
        100.0, 900.0, 1000.0, 10000.0, 100000.0
    ])
    ap.add_argument("--lat-ms", type=float, default=0.3)
    ap.add_argument("--tfull-ms", type=float, default=None)
    ap.add_argument("--tfull-label", default="Orin NX (published benchmark)")
    args = ap.parse_args()
    assert self_test()
    print("self-test of the skip graph logic: OK\n")
    from ultralytics import YOLO

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: CUDA is not available. Timings are not representative,\n         tensor"
              " sizes are still correct.\n")
    net = YOLO(args.model).model.to(dev).eval()
    if args.half and dev == "cuda":
        net = net.half()
    dtype = next(net.parameters()).dtype
    elem_bytes = torch.zeros(1, dtype=dtype).element_size()
    layers = list(net.model)
    n = len(layers)
    names = [type(m).__name__ for m in layers]
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"model {args.model}: {n} layers, device {dev} ({gpu}), type {dtype} ({elem_bytes}"
          f" B/element), imgsz {args.imgsz}")
    sizes = {}
    shapes = {}
    outputs = {}
    times = defaultdict(float)
    handles = []
    state = {"t0": None}

    def pre_hook(idx):
        def f(mod, inp):
            if dev == "cuda":
                torch.cuda.synchronize()
            state["t0"] = time.perf_counter()

        return f

    def post_hook(idx):
        def f(mod, inp, out):
            if dev == "cuda":
                torch.cuda.synchronize()
            times[idx] += time.perf_counter() - state["t0"]
            outputs[idx] = count_tensors(out)
            t = out
            while isinstance(t, (list, tuple)):
                t = t[0]
            if torch.is_tensor(t):
                sizes[idx] = t.numel() * t.element_size()
                shapes[idx] = tuple(t.shape)

        return f

    for i, m in enumerate(layers):
        handles.append(m.register_forward_pre_hook(pre_hook(i)))
        handles.append(m.register_forward_hook(post_hook(i)))
    x = torch.zeros(1, 3, args.imgsz, args.imgsz, device=dev, dtype=dtype)
    t_full_runs = []
    with torch.no_grad():
        for _ in range(args.warmup):
            net(x)
        times.clear()
        for _ in range(args.repeats):
            if dev == "cuda":
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            for _ in range(args.runs):
                net(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_full_runs.append(1000.0 * (time.perf_counter() - t_start) / args.runs)
    for h in handles:
        h.remove()
    t_full_measured = sum(t_full_runs) / len(t_full_runs)
    spread = max(t_full_runs) - min(t_full_runs)
    per_layer_ms = {i: 1000.0 * times[i] / (args.runs * args.repeats) for i in range(n)}
    total_layer_ms = sum(per_layer_ms.values())
    print(f"\nfull inference time (with hooks, {args.repeats}x{args.runs} runs):"
          f" {t_full_measured:.3f} ms, spread {spread:.3f} ms")
    print(f"sum over layers: {total_layer_ms:.3f} ms, larger because hooks synchronize at every"
          " layer")
    t_full = args.tfull_ms if args.tfull_ms else t_full_measured
    t_src = args.tfull_label if args.tfull_ms else f"measured here ({gpu})"
    print(f"T_full used for the budget: {t_full:.3f} ms [{t_src}]")
    last = last_consumers(layers)
    cross = crossing_sets(layers)
    several = [i for i in range(n) if last[i] > i and outputs.get(i) != 1]
    if several:
        raise SystemExit(f"layers {several} have several output tensors: count each tensor apart")
    total_bytes = crossing_bytes(last, [sizes.get(i, 0) for i in range(n)])

    def budget_bytes(alpha, bw, tf):
        return max(0.0, alpha * tf - args.lat_ms) * bw * BYTES_PER_MBPS_MS

    rows = []
    cum = 0.0
    for k in range(n - 1):
        cum += per_layer_ms[k]
        alpha = cum / total_layer_ms
        idxs = cross[k]
        parts = {i: sizes.get(i, 0) for i in idxs}
        d_bytes = total_bytes[k]
        assert d_bytes == sum(parts.values())
        b_main = budget_bytes(alpha, args.bw_mbps, t_full)
        b_alpha1 = budget_bytes(1.0, args.bw_mbps, t_full)
        win_ms = alpha * t_full - args.lat_ms
        req_bw = d_bytes / (BYTES_PER_MBPS_MS * win_ms) if win_ms > 0 else float("inf")
        rows.append(
            dict(
                cut_after=k, layer=names[k], alpha=alpha, n_crossing=len(idxs), crossing=idxs,
                crossing_bytes=parts, d_bytes=d_bytes, d_kib=d_bytes / KIB, budget_bytes=b_main,
                budget_kib=b_main / KIB, budget_alpha1_kib=b_alpha1 / KIB, feasible=bool(
                    d_bytes <= b_main), feasible_even_at_alpha1=bool(d_bytes <= b_alpha1),
                margin_kib=(b_main - d_bytes) / KIB, req_bw_mbps=req_bw, out_shape=shapes.get(k),
                bw_scan={
                    f"{bw:g}": bool(d_bytes <= budget_bytes(alpha, bw, t_full))
                    for bw in args.bw_list
                }))
    feasible = [r for r in rows if r["feasible"]]
    print()
    hdr = (
        f"{'cut':>6} {'layer':<14} {'alpha':>6} {'tens.':>6} {'d_t, KiB':>10} {'budget, KiB':>12}"
        f" {'margin, KiB':>11} {'req. B, Mbit/s':>16}  output shape")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mark = " +" if r["feasible"] else ""
        rb = "inf" if r["req_bw_mbps"] == float("inf") else f"{r['req_bw_mbps']:.0f}"
        print(f"{r['cut_after']:>6} {r['layer']:<14} {r['alpha']:>6.3f} {r['n_crossing']:>6}"
              f" {r['d_kib']:>10.1f} {r['budget_kib']:>12.1f} {r['margin_kib']:>11.1f}"
              f" {rb:>16}{mark}  {r['out_shape']}")
    print()
    cheapest = min(rows, key=lambda r: r["d_bytes"])
    best_req = min(rows, key=lambda r: r["req_bw_mbps"])
    b_alpha1_kib = budget_bytes(1.0, args.bw_mbps, t_full) / KIB
    if feasible:
        best = max(feasible, key=lambda r: r["margin_kib"])
        print(
            f"FEASIBLE CUTS: {len(feasible)} of {len(rows)} (B = {args.bw_mbps:g} Mbit/s, T_full"
            f" = {t_full:.3f} ms).")
        print(
            f"Best: after layer {best['cut_after']} ({best['layer']}): d_t = {best['d_kib']:.1f}"
            f" KiB, margin {best['margin_kib']:.1f} KiB, alpha = {best['alpha']:.3f}.")
    else:
        print(f"NO FEASIBLE CUTS (B = {args.bw_mbps:g} Mbit/s, T_full = {t_full:.3f} ms).")
        print(
            f"Cheapest cut: after layer {cheapest['cut_after']} ({cheapest['layer']}): d_t ="
            f" {cheapest['d_kib']:.1f} KiB against the budget {cheapest['budget_kib']:.1f} KiB.")
        print(f"Most favourable: after layer {best_req['cut_after']} ({best_req['layer']}):"
              f" required channel is at least {best_req['req_bw_mbps']:.0f} Mbit/s.")
    print()
    print(
        "Independence of alpha: the budget at the most favourable alpha = 1 is"
        f" {b_alpha1_kib:.1f} KiB; the smallest d_t over all cuts is {cheapest['d_kib']:.1f} KiB"
        f" (layer {cheapest['cut_after']}).")
    if cheapest["d_bytes"] > budget_bytes(1.0, args.bw_mbps, t_full):
        print(
            "  => the conclusion does not depend on time profiling: no cut passes for ANY alpha.")
    else:
        print(
            "  => the conclusion depends on alpha; time must be profiled on the target platform.")
    print()
    print("Channel family (number of feasible cuts):")
    for bw in args.bw_list:
        cnt = sum((1 for r in rows if r["bw_scan"][f"{bw:g}"]))
        print(f"  B = {bw:>9g} Mbit/s : {cnt:>2} of {len(rows)}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            dict(model=args.model, imgsz=args.imgsz, device=dev, gpu=gpu, dtype=str(dtype),
                 elem_bytes=elem_bytes, warmup=args.warmup, runs=args.runs, repeats=args.repeats,
                 t_full_measured_ms=t_full_measured, t_full_runs_ms=t_full_runs,
                 t_full_used_ms=t_full, t_full_source=t_src, total_layer_ms=total_layer_ms,
                 bw_mbps=args.bw_mbps, bw_list=args.bw_list, lat_ms=args.lat_ms,
                 layer_names=names, per_layer_ms=per_layer_ms, sizes_bytes=sizes, shapes={
                     k: list(v) for k, v in shapes.items()
                 }, rows=rows), f, indent=1, ensure_ascii=False)
    print(f"\nsaved {args.out}")

if __name__ == "__main__":
    main()
