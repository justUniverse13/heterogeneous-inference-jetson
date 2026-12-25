from fusion_rules import *

kept_indices, raw_boxes, rule_results = pickle.load(open("s.pkl", "rb"))
gt_boxes = collections.defaultdict(list)
for a in GT.dataset["annotations"]:
    x, y, w, h = a["bbox"]
    gt_boxes[a["image_id"]].append((x, y, x + w, y + h))
counts = collections.Counter()
for i, (b, s) in raw_boxes.items():
    k, k2 = (kept_indices[i][0], kept_indices[i][1])
    g = np.array(gt_boxes[i]).reshape(-1, 4)
    for r in np.setdiff1d(k, k2):
        I = intersection(b[r:r + 1], g)[0]
        iou = I / (box_area(b[r:r + 1]) + box_area(g) - I)
        j = iou.argmax()
        lo = b[r, 3] - b[r, 1] < 64
        counts["<64" if lo else ">=64", "total"] += 1
        if iou[j] >= 0.5:
            counts["<64" if lo else ">=64",
                   ("person <64" if g[j, 3] - g[j, 1] < 64 else "person 64-70" if g[j, 3] -
                    g[j, 1] < 70 else "person >=70")] += 1
print(dict(counts))

def merge_by_union(b, s, t=0.7):
    o = np.argsort(-s, kind="stable")
    b, s = (b[o].astype(float), s[o])
    a = box_area(b)
    I = intersection(b, b)
    union_area = a[:, None] + a[None] - I
    al = np.ones(len(b), bool)
    B = []
    Z = []
    for i in range(len(b)):
        if not al[i]:
            continue
        m = al & ((I[i] / union_area[i] > 0.55) | (I[i] / a >= t))
        m[:i + 1] = False
        al &= ~m
        q = np.concatenate([b[i:i + 1], b[m]])
        B.append((q[:, 0].min(), q[:, 1].min(), q[:, 2].max(), q[:, 3].max()))
        Z.append(s[i])
    return (np.array(B).reshape(-1, 4), np.array(Z))

e, _ = evaluate({i: merge_by_union(*v) for i, v in raw_boxes.items()})
print("union under the condition of rule 2", e)
