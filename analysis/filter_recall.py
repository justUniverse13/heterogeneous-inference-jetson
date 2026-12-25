import os
import pandas as pd, numpy as np, glob, re, sys

SEQ = {"nx2": "MOT20-01", "nx3": "MOT20-02", "nx4": "MOT20-03", "nano1": "MOT20-05"}
det = pd.read_csv(sys.argv[1])
RUNS = sys.argv[2]
D = {
    s: {f: g[["x1", "y1", "x2", "y2"]].values for f, g in det[det.seq == q].groupby("frame")}
    for s, q in SEQ.items()
}
GT = {}
for s, q in SEQ.items():
    g = pd.read_csv(os.path.join(os.environ.get("MOT20_DIR", "datasets/MOT20"), "train", q, "gt/gt.txt"), header=None,
                    names="f id x y w h conf cls vis".split())
    g = g[(g.conf == 1) & (g.cls == 1) & (g.vis >= 0.25)]
    GT[s] = {f: np.c_[gg.x, gg.y, gg.x + gg.w, gg.y + gg.h] for f, gg in g.groupby("f")}

def nmatch(gt, dt):
    if len(gt) == 0 or len(dt) == 0:
        return 0
    ix1 = np.maximum(gt[:, None, 0], dt[None, :, 0])
    iy1 = np.maximum(gt[:, None, 1], dt[None, :, 1])
    ix2 = np.minimum(gt[:, None, 2], dt[None, :, 2])
    iy2 = np.minimum(gt[:, None, 3], dt[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    b = (dt[:, 2] - dt[:, 0]) * (dt[:, 3] - dt[:, 1])
    iou = inter / (a[:, None] + b[None, :] - inter)
    m = 0
    used = set()
    for gi in np.argsort(-iou.max(1)):
        j = np.argmax(np.where([k not in used for k in range(len(dt))], iou[gi], -1))
        if iou[gi, j] >= 0.5 and j not in used:
            used.add(j)
            m += 1
    return m

cache = {}

def M(s, gf, df):
    k = (s, gf, df)
    if k not in cache:
        cache[k] = nmatch(GT[s].get(gf, np.zeros((0, 4))), D[s].get(df, np.zeros((0, 4))))
    return cache[k]

rows = []
for r in sorted(glob.glob(f"{RUNS}/proposed_*_th*_wall_s*")):
    fil, th, seed = re.search("proposed_(\\w+)_th([\\d.]+)_wall_s(\\d)", r).groups()
    for s in SEQ:
        x = pd.read_csv(f"{r}/frames_src{s}.csv")
        fr = x.file.str[:6].astype(int).values
        ps = x.passed.values
        ngt = np.array([len(GT[s].get(f, ())) for f in fr])
        last = None
        hit_hold = 0
        hit_drop = 0
        gt_drop = 0
        hit_all = 0
        for f, p, n in zip(fr, ps, ngt):
            full = M(s, f, f)
            hit_all += full
            if p:
                last = f
                hit_hold += full
            else:
                gt_drop += n
                hit_drop += full
                hit_hold += M(s, f, last) if last is not None else 0
        rows.append(
            dict(fil=fil, th=th, seed=int(seed), src=s, pass_frac=ps.mean(), gt=ngt.sum(),
                 recall_all=hit_all / ngt.sum(), recall_hold=hit_hold / ngt.sum(),
                 recall_on_dropped=hit_drop / gt_drop if gt_drop else np.nan,
                 gt_dropped_share=gt_drop / ngt.sum()))
    print(r, flush=True)
R = pd.DataFrame(rows)
R.to_csv("filter_recall.csv", index=False)
pd.set_option("display.width", 200)
print(
    R.groupby(["th", "fil"])[[
        "pass_frac", "recall_all", "recall_hold", "recall_on_dropped", "gt_dropped_share"
    ]].mean().round(4))
print(
    R.groupby(["th", "src", "fil"])[["pass_frac", "recall_hold",
                                     "recall_on_dropped"]].mean().round(4).to_string())
