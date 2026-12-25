import os
import gzip, json, sys, io, contextlib, collections, pickle, time, numpy as np

DATA = os.environ.get("DATA_DIR", "data") + "/"
sys.path.insert(0, DATA)
import decomposition_experiment as decomposition
from sahi.postprocess.combine import GreedyNMMPostprocess
from sahi.prediction import ObjectPrediction
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def box_area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

def intersection(a, b):
    return np.maximum(
        0,
        np.minimum(a[:, None, 2], b[None, :, 2]) -
        np.maximum(a[:, None, 0], b[None, :, 0])) * np.maximum(
            0,
            np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))

def suppress_by_iou(b, s):
    return np.array(sorted(decomposition.nms(b, s, 0.55)), int)

def suppress_by_containment(b, s, k, t=0.7):
    b, s = (b[k], s[k])
    I = intersection(b, b)
    return k[~((I >= t * box_area(b)[:, None]) & (s[None] > s[:, None])).any(1)]

def suppress_by_ios(b, s, k, t=0.7):
    o = k[np.argsort(-s[k], kind="stable")]
    bb = b[o]
    a = box_area(bb)
    I = intersection(bb, bb) / np.minimum(a[:, None], a[None])
    al = np.ones(len(o), bool)
    for i in range(len(o)):
        if al[i]:
            al[i + 1:] &= ~(I[i, i + 1:] >= t)
    return np.sort(o[al])

def suppress_by_coverage(b, s, k, t=0.5):
    o = k[np.argsort(-s[k], kind="stable")]
    kept = []
    for i in o:
        x0, y0, x1, y1 = b[i]
        w, h = (max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0))))
        m = np.zeros((h, w), bool)
        if kept:
            K = b[kept]
            q = (K[:, 0] < x1) & (K[:, 2] > x0) & (K[:, 1] < y1) & (K[:, 3] > y0)
            for z in K[q]:
                m[max(0, int(round(z[1] - y0))):max(0, int(round(z[3] - y0))),
                  max(0, int(round(z[0] - x0))):max(0, int(round(z[2] - x0)))] = True
        if m.mean() < t:
            kept.append(i)
    return np.sort(np.array(kept, int))

sahi_merge = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS", class_agnostic=False)

def merge_by_sahi(b, s):
    r = sahi_merge([
        ObjectPrediction(bbox=[float(v)
                               for v in q], category_id=0, category_name="p", score=float(z))
        for q, z in zip(b, s)
    ])
    return (np.array([q.bbox.to_xyxy() for q in r], float).reshape(-1, 4),
            np.array([q.score.value for q in r], float))

def load_boxes(n):
    d = json.load(gzip.open(DATA + f"fusion_data/boxes_{n}.json.gz", "rt"))
    out = {}
    for r in d["images"]:
        q = [(x[0] + p["tile"][0], x[1] + p["tile"][1], x[2] + p["tile"][0], x[3] + p["tile"][1],
              x[4]) for p in r["parts"] for x in p["b"] if x[5] == 0]
        q = np.array(q, np.float32).reshape(-1, 5)
        out[r["image_id"]] = (q[:, :4], q[:, 4])
    return (d, out)

q = contextlib.redirect_stdout(io.StringIO())
with q:
    GT = COCO(DATA + "dts_a/instances_all.json")
for a in GT.dataset["annotations"]:
    a["area"] = a["bbox"][3]**2
with q:
    GT.createIndex()
images = GT.dataset["images"]
sequence_of = {i["id"]: i["sequence"] for i in images}

def evaluate(dets):
    L = [
        dict(image_id=i, category_id=1, bbox=[
            float(b[0]), float(b[1]),
            float(b[2] - b[0]), float(b[3] - b[1])
        ], score=float(z)) for i, (B, rule_results) in dets.items()
        for b, z in zip(B, rule_results)
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        dt = GT.loadRes(L)
        for a in dt.dataset["annotations"]:
            a["area"] = a["bbox"][3]**2
        dt.createIndex()
        e = COCOeval(GT, dt, "bbox")
        e.params.areaRng = [[0, 10000000000.0], [0, 64**2], [64**2, 128**2],
                            [128**2, 10000000000.0]]
        e.params.areaRngLbl = ["all", "small", "medium", "large"]
        e.params.maxDets = [100, 300, 500]
        e.evaluate()
        e.accumulate()
    P, R = (e.eval["precision"], e.eval["recall"])
    f = lambda x: float(x[x > -1].mean())
    o = {"n": len(L)}
    for m, M in enumerate((100, 300, 500)):
        o[M] = dict(mAP=f(P[:, :, 0, 0, m]), mAP50=f(P[0, :, 0, 0, m]), AP_s=f(P[:, :, 0, 1, m]),
                    AP_m=f(P[:, :, 0, 2, m]), AP_l=f(P[:, :, 0, 3, m]), AR_all=f(R[:, 0, 0, m]),
                    AR_s=f(R[:, 0, 1, m]), AR_m=f(R[:, 0, 2, m]), AR_l=f(R[:, 0, 3, m]))
    per = {}
    for x in e.evalImgs[:len(e.params.imgIds)]:
        if x:
            per[x["image_id"]] = (np.array(x["dtScores"]), x["dtMatches"] > 0,
                                  int((x["gtIgnore"] == 0).sum()))
    return (o, per)

def evaluate_and_save(n, X):
    import os

    if not os.path.exists(f"E_{n}.pkl"):
        pickle.dump(evaluate(X), open(f"E_{n}.pkl", "wb"))

if __name__ == "__main__":
    import os, sys

    if sys.argv[1] == "mk":
        meta, raw_boxes = load_boxes("grid")
        rule_results = {k: {} for k in ("1", "2", "3", "4", "5")}
        kept_indices = {}
        for i, (b, s) in raw_boxes.items():
            k = suppress_by_iou(b, s)
            k2, k3, k5 = (suppress_by_containment(b, s, k), suppress_by_ios(b, s, k),
                          suppress_by_coverage(b, s, k))
            kept_indices[i] = (k, k2, k3, k5)
            for n, z in (("1", k), ("2", k2), ("3", k3), ("5", k5)):
                rule_results[n][i] = (b[z], s[z])
            rule_results["4"][i] = merge_by_sahi(b, s)
        for n in ("native", "v1920"):
            _, rule_results[n] = load_boxes(n)
            rule_results[n + "_contained"] = {
                i: (b[z], s[z]) for i, (b, s) in rule_results[n].items()
                for z in [suppress_by_containment(b, s, suppress_by_iou(b, s))]
            }
        for t in (0.5, 0.6, 0.8, 0.9):
            for nm, f in (("2", suppress_by_containment), ("3", suppress_by_ios)):
                rule_results[f"{nm}@{t}"] = {
                    i: (b[z], s[z]) for i, (b, s) in raw_boxes.items()
                    for z in [f(b, s, kept_indices[i][0], t)]
                }
        pickle.dump((kept_indices, raw_boxes, rule_results), open("s.pkl", "wb"))
        print("mk ok")
    else:
        kept_indices, raw_boxes, rule_results = pickle.load(open("s.pkl", "rb"))
        for n in sys.argv[2:]:
            evaluate_and_save(n, rule_results[n])
            print(n, "ok", flush=True)
