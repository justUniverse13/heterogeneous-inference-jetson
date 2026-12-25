import pickle, json, numpy as np, collections
from fusion_rules import *

kept_indices, raw_boxes, rule_results = pickle.load(open("s.pkl", "rb"))
per_image = {
    n: pickle.load(open(f"E_{n}.pkl", "rb"))[1]
    for n in ("1", "2", "3", "4", "5", "native", "v1920")
}
ids = [i["id"] for i in images]
recall_grid = np.linspace(0, 1, 101)
gt_boxes = collections.defaultdict(list)
for a in GT.dataset["annotations"]:
    x, y, w, h = a["bbox"]
    gt_boxes[a["image_id"]].append((x, y, x + w, y + h))
print("annotations", sum(map(len, gt_boxes.values())), "per frame",
      np.mean([len(gt_boxes[i]) for i in ids]))
counts = collections.Counter()
for i in ids:
    b, s = raw_boxes[i]
    k, k2, k3, k5 = kept_indices[i]
    rem = np.setdiff1d(k, k2)
    g = np.array(gt_boxes[i]).reshape(-1, 4)
    if len(k) == 0 or len(g) == 0:
        counts["removed"] += len(rem)
        continue
    I = intersection(b, g)
    iou = I / (box_area(b)[:, None] + box_area(g)[None] - I)
    kept = iou[k2]
    cov = (kept >= 0.5).any(0)
    best = kept.max(0) if len(k2) else np.zeros(len(g))
    lost = set()
    for r in rem:
        counts["removed"] += 1
        j = iou[r].argmax()
        h = g[j, 3] - g[j, 1]
        if iou[r, j] >= 0.5:
            counts["removed_matched"] += 1
            counts["removed_matched_h_lt_64"] += h < 64
            counts["removed_matched_h_64_128"] += 64 <= h < 128
            counts["removed_matched_h_ge_128"] += h >= 128
            if cov[j]:
                counts["other_box_kept"] += 1
                counts["other_box_better"] += best[j] >= iou[r, j]
            else:
                lost.add(int(j))
        else:
            counts["removed_false"] += 1
        counts["removed_lower_than_64"] += b[r, 3] - b[r, 1] < 64
    counts["people_lost"] += len(lost)
    counts["people_found_before"] += int((iou[k] >= 0.5).any(0).sum())
    counts["people_found_after"] += int(cov.sum())
    d23 = np.setxor1d(k2, k3)
    counts["rules_2_3_differ"] += len(d23)
    a = np.setdiff1d(k2, k3)
    counts["kept_by_rule_2_only"] += len(a)
    counts["kept_by_rule_2_only_matched"] += int((iou[a].max(1) >= 0.5).sum()) if len(a) else 0
    kc = (iou[k3] >= 0.5).any(0) if len(k3) else np.zeros(len(g), bool)
    counts["kept_by_rule_2_only_missed_by_3"] += sum(
        (1 for r in a if iou[r].max() >= 0.5 and (not kc[iou[r].argmax()])))
    counts["kept_by_rule_3_only"] += len(np.setdiff1d(k3, k2))
    counts["people_found_after_3"] += int(kc.sum())
    B4 = np.array(rule_results["4"][i][0]).reshape(-1, 4)
    I4 = intersection(B4, g)
    counts["people_found_after_4"] += int((I4 / (box_area(B4)[:, None] + box_area(g)[None] - I4)
                                           >= 0.5).any(0).sum())
print(dict(counts))

def prepare(n, md):
    o = {}
    for i in ids:
        if i in per_image[n]:
            s, m, g = per_image[n][i]
            o[i] = (s[:md], m[:, :md], g)
        else:
            o[i] = (np.zeros(0), np.zeros((10, 0), bool), len(gt_boxes[i]))
    return o

def average_precision(o, sel):
    s = np.concatenate([o[i][0] for i in sel])
    m = np.concatenate([o[i][1] for i in sel], 1)
    ng = sum((o[i][2] for i in sel))
    k = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(m[:, k], 1)
    n = np.arange(1, len(s) + 1)
    r = []
    for t in range(10):
        rc = tp[t] / ng
        pr = np.maximum.accumulate((tp[t] / n)[::-1])[::-1]
        ix = np.searchsorted(rc, recall_grid, side="left")
        r.append(np.where(ix < len(pr), pr[np.minimum(ix, len(pr) - 1)], 0).mean())
    return (np.mean(r), r[0])

by_sequence = collections.defaultdict(list)
for i in ids:
    by_sequence[sequence_of[i]].append(i)
out = {}
for md in (100, 500):
    P = {n: prepare(n, md) for n in ("1", "2", "3", "4", "5", "native", "v1920")}
    print(md, {n: tuple((round(v, 4) for v in average_precision(P[n], ids)))
               for n in P}, flush=True)
    rng = np.random.default_rng(15)
    differences = collections.defaultdict(list)
    for _ in range(1000):
        sel = np.concatenate([rng.choice(v, len(v)) for v in by_sequence.values()])
        a = {n: average_precision(P[n], sel) for n in P}
        for x, y in (("2", "1"), ("2", "3"), ("2", "4"), ("2", "5"), ("native", "2"),
                     ("native", "4"), ("v1920", "2")):
            for q in (0, 1):
                differences[f"{x}-{y}", ("mAP", "mAP50")[q]].append(a[x][q] - a[y][q])
    for k, v in differences.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        base = (average_precision(P[k[0].split("-")[0]], ids)[0 if k[1] == "mAP" else 1] -
                average_precision(P[k[0].split("-")[1]], ids)[0 if k[1] == "mAP" else 1])
        out[f"{md} {k}"] = (base, lo, hi)
        print(md, k, f"{base:.4f} ({lo:.4f}..{hi:.4f})", flush=True)
