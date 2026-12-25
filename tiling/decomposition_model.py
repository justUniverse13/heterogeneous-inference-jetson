import json
import math
import numpy as np

rng = np.random.default_rng(20260914)
W, H = (1920, 1080)
TILE = 640

def n_tiles_1d(length, tile, overlap):
    if length <= tile:
        return 1
    stride = tile - overlap
    return int(math.ceil((length - tile) / stride)) + 1

def n_tiles_2d(w, h, tile, overlap):
    return n_tiles_1d(w, tile, overlap) * n_tiles_1d(h, tile, overlap)

def redundancy(w, h, tile, overlap):
    return n_tiles_2d(w, h, tile, overlap) * tile * tile / (w * h)

def tile_origins(length, tile, overlap):
    if length <= tile:
        return [0]
    stride = tile - overlap
    xs = list(range(0, length - tile + 1, stride))
    if xs[-1] != length - tile:
        xs.append(length - tile)
    return xs

def p_contained_1d(d, tile, overlap, length):
    if d > tile:
        return 0.0
    hi = length - d
    if hi <= 0:
        return 1.0
    ivs = sorted(((a, min(a + tile - d, hi)) for a in tile_origins(length, tile, overlap)))
    total, cur_a, cur_b = (0.0, None, None)
    for a, b in ivs:
        if b < a:
            continue
        if cur_a is None:
            cur_a, cur_b = (a, b)
        elif a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = (a, b)
    if cur_a is not None:
        total += cur_b - cur_a
    return min(1.0, total / hi)

def p_contained_2d(d, tile, overlap, w=W, h=H):
    return p_contained_1d(d, tile, overlap, w) * p_contained_1d(d, tile, overlap, h)

def mc_contained(d, tile, overlap, w=W, h=H, n=200000):
    xs = np.array(tile_origins(w, tile, overlap))
    ys = np.array(tile_origins(h, tile, overlap))
    ox = rng.uniform(0, w - d, n)
    oy = rng.uniform(0, h - d, n)
    inside_x = ((ox[:, None] >= xs[None, :]) &
                (ox[:, None] + d <= xs[None, :] + tile)).any(axis=1)
    inside_y = ((oy[:, None] >= ys[None, :]) &
                (oy[:, None] + d <= ys[None, :] + tile)).any(axis=1)
    return float((inside_x & inside_y).mean())

def selection_tradeoff(n_tiles, occupancy, dprime, keep_ratios, trials=4000):
    out = []
    for kr in keep_ratios:
        k = max(1, int(round(kr * n_tiles)))
        lost = np.empty(trials)
        for t in range(trials):
            has_obj = rng.random(n_tiles) < occupancy
            score = rng.normal(0.0, 1.0, n_tiles) + dprime * has_obj
            keep = np.argsort(score)[::-1][:k]
            mask = np.zeros(n_tiles, bool)
            mask[keep] = True
            n_obj = has_obj.sum()
            lost[t] = (has_obj & ~mask).sum() / n_obj if n_obj else 0.0
        out.append(
            dict(keep_ratio=float(kr), saving=float(1 - k / n_tiles), object_loss=float(
                lost.mean()), object_loss_p95=float(np.percentile(lost, 95))))
    return out

def sustainable_fps(n_tiles_per_frame, service_ms):
    agg_rate = sum((1000.0 / s for s in service_ms))
    return agg_rate / n_tiles_per_frame

if __name__ == "__main__":
    res = {}
    overlaps = [0, 32, 64, 96, 128, 160, 192]
    sizes = [16, 32, 64, 96, 128, 192]
    cont = []
    for d in sizes:
        for o in overlaps:
            cont.append(
                dict(d=d, overlap=o, analytic=p_contained_2d(d, TILE, o), mc=mc_contained(
                    d, TILE, o)))
    res["containment"] = cont
    worst = max((abs(c["analytic"] - c["mc"]) for c in cont))
    print(f"1. Containment: max |analytic - MC| = {worst:.4f}")
    for d in sizes:
        o_needed = next((o for o in range(0, TILE, 2) if p_contained_2d(d, TILE, o) >= 0.999999))
        print(f"   object {d:3d} px -> overlap needed for full containment: {o_needed:3d} px")
    red = [
        dict(overlap=o, tiles=n_tiles_2d(W, H, TILE, o), redundancy=redundancy(W, H, TILE, o))
        for o in range(0, 257, 16)
    ]
    res["redundancy"] = red
    print("\n2. Redundancy (1920x1080, tile 640):")
    for r in red[::4]:
        print(f"   overlap {r['overlap']:3d} px -> {r['tiles']:2d} tiles, redundancy"
              f" x{r['redundancy']:.2f}")
    n_t = n_tiles_2d(3840, 2160, TILE, 64)
    keep = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    sel = {}
    for dp in (1.0, 2.0, 3.0):
        sel[f"dprime_{dp}"] = selection_tradeoff(n_t, 0.45, dp, keep)
    res["selection"] = sel
    res["n_tiles_baseline"] = n_t
    print(f"\n3. Adaptive selection (4K frame, {n_t} tiles, occupancy 0.45):")
    for dp, rows in sel.items():
        r80 = next((r for r in rows if abs(r["keep_ratio"] - 0.8) < 1e-09))
        print(f"   {dp}: keep 80% -> saving {r80['saving'] * 100:.0f}%, object loss"
              f" {r80['object_loss'] * 100:.1f}% (p95 {r80['object_loss_p95'] * 100:.1f}%)")
    nodes = [4.13, 4.13, 4.57]
    tp = []
    for label, n in (("uniform grid", n_t), ("adaptive, keep 0.8", round(0.8 * n_t))):
        tp.append(dict(config=label, tiles=n, fps=sustainable_fps(n, nodes)))
    res["throughput"] = tp
    print("\n4. Sustainable frame rate (2x 4.13 ms + 1x 4.57 ms nodes):")
    for t in tp:
        print(f"   {t['config']:20s} {t['tiles']:2d} tiles/frame -> {t['fps']:.1f} fps")
    gain = tp[1]["fps"] / tp[0]["fps"] - 1
    print(f"   gain from adaptive selection: {gain * 100:+.1f}%")
    json.dump(res, open("decomp_results.json", "w"), indent=2)
    print("\nSaved decomp_results.json")
