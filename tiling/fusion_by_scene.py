import collections
import os
import pickle
import numpy as np
from fusion_rules import (GT, box_area, evaluate, images, intersection, sequence_of,
                          suppress_by_iou)

BLOCK = 10
REPEATS = 1000
RECALL = np.linspace(0, 1, 101)

def sequential(b, s, k, t=0.7):
    o = k[np.argsort(-s[k], kind="stable")]
    area, inter = (box_area(b[o]), intersection(b[o], b[o]))
    kept = []
    for i in range(len(o)):
        if not any(inter[i, j] >= t * area[i] and s[o[j]] > s[o[i]] for j in kept):
            kept.append(i)
    return np.sort(o[kept])

def prepare(per, ids, people, limit=100):
    out = {}
    for i in ids:
        if i in per:
            s, m, g = per[i]
            out[i] = (s[:limit], m[:, :limit], g)
        else:
            out[i] = (np.zeros(0), np.zeros((10, 0), bool), people[i])
    return out

def average_precision(o, sel):
    s = np.concatenate([o[i][0] for i in sel])
    m = np.concatenate([o[i][1] for i in sel], 1)
    total = sum(o[i][2] for i in sel)
    k = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(m[:, k], 1)
    n = np.arange(1, len(s) + 1)
    r = []
    for t in range(10):
        pr = np.maximum.accumulate((tp[t] / n)[::-1])[::-1]
        ix = np.searchsorted(tp[t] / total, RECALL, side="left")
        r.append(np.where(ix < len(pr), pr[np.minimum(ix, len(pr) - 1)], 0).mean())
    return np.mean(r)

def cached(name, detections):
    f = f"E_{name}.pkl"
    if not os.path.exists(f):
        pickle.dump(evaluate(detections), open(f, "wb"))
    return pickle.load(open(f, "rb"))[1]

if __name__ == "__main__":
    kept, raw, rules = pickle.load(open("s.pkl", "rb"))
    ids = [i["id"] for i in images]
    people = collections.Counter(a["image_id"] for a in GT.dataset["annotations"])
    rules["2s"] = {}
    counts = collections.Counter()
    for i, (b, s) in raw.items():
        k, k2 = (suppress_by_iou(b, s), kept[i][1])
        ks = sequential(b, s, k)
        rules["2s"][i] = (b[ks], s[ks])
        counts["after_iou"] += len(k)
        counts["removed_simultaneous"] += len(k) - len(k2)
        counts["removed_sequential"] += len(k) - len(ks)
    print(dict(counts))
    names = ("1", "2", "2s", "4", "native")
    data = {n: prepare(cached(n, rules[n]), ids, people) for n in names}
    scenes = collections.defaultdict(list)
    for i in ids:
        scenes[sequence_of[i]].append(i)
    print("scene", names)
    for q, v in sorted(scenes.items()):
        print(q, len(v), [round(float(average_precision(data[n], v)), 4) for n in names])
    print("all", [round(float(average_precision(data[n], ids)), 4) for n in names])
    rng = np.random.default_rng(27)
    diff = collections.defaultdict(list)
    pairs = (("2", "1"), ("2", "4"), ("2", "native"), ("2", "2s"))
    for _ in range(REPEATS):
        sel = []
        for v in scenes.values():
            v = np.array(sorted(v))
            blocks = -(-len(v) // BLOCK)
            start = rng.integers(0, max(1, len(v) - BLOCK + 1), blocks)
            sel += list(np.concatenate([v[a:a + BLOCK] for a in start])[:len(v)])
        a = {n: average_precision(data[n], sel) for n in names}
        for x, y in pairs:
            diff[x, y].append(a[x] - a[y])
    for (x, y), v in diff.items():
        base = average_precision(data[x], ids) - average_precision(data[y], ids)
        low, high = np.percentile(v, [2.5, 97.5])
        print(f"{x} - {y}: {base:.4f} ({low:.4f}; {high:.4f})")
