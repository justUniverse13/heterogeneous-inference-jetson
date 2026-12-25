import argparse
import json
import os
from collections import defaultdict
import numpy as np

SMALL_H = 64.0
CONTAIN_THR = 0.7
NMS_THR = 0.55

def load_gt(path):
    d = json.load(open(path, encoding="utf-8"))
    by_img = defaultdict(list)
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        by_img[a["image_id"]].append((x, y, w, h, a.get("visibility", 1.0)))
    return (d, by_img)

def dataset_stats(gt):
    anns, imgs = (gt["annotations"], gt["images"])
    h = np.array([a["bbox"][3] for a in anns], dtype=float)
    w = np.array([a["bbox"][2] for a in anns], dtype=float)
    vis = np.array([a.get("visibility", 1.0) for a in anns], dtype=float)
    seqs = sorted({im.get("sequence", "?") for im in imgs})
    return dict(images=len(imgs), annotations=len(anns), sequences=seqs, height_median=float(
        np.median(h)), height_p10=float(np.percentile(h, 10)), height_p90=float(
            np.percentile(h, 90)), width_median=float(np.median(w)), n_small=int(
                (h < SMALL_H).sum()), share_small_pct=float(
                    100 * (h < SMALL_H).mean()), n_area_small=int((w * h < 32**2).sum()),
                share_area_small_pct=float(100 * (w * h < 32**2).mean()), visibility_median=float(
                    np.median(vis)), share_vis_below_05_pct=float(100 * (vis < 0.5).mean()))

def short_box_composition(dets_path, by_img):
    raw = json.load(open(dets_path, encoding="utf-8"))
    cls = {d.get("yolo_cls") for d in raw}
    assert cls <= {0}, f"in {dets_path} classes other than person: {cls}"
    per_img = defaultdict(list)
    for d in raw:
        if d["bbox"][3] < SMALL_H:
            per_img[d["image_id"]].append(d["bbox"])
    tot = matched = fragment = other = 0
    host_vis, host_h = ([], [])
    for img_id, dlist in per_img.items():
        g = np.array(by_img.get(img_id, []), dtype=float)
        if len(g) == 0:
            other += len(dlist)
            tot += len(dlist)
            continue
        gx, gy, gw, gh, gv = (g[:, 0], g[:, 1], g[:, 2], g[:, 3], g[:, 4])
        for dx, dy, dw, dh in dlist:
            tot += 1
            ix = np.maximum(0, np.minimum(dx + dw, gx + gw) - np.maximum(dx, gx))
            iy = np.maximum(0, np.minimum(dy + dh, gy + gh) - np.maximum(dy, gy))
            inter = ix * iy
            iou = inter / (dw * dh + gw * gh - inter + 1e-09)
            contain = inter / (dw * dh + 1e-09)
            small = gh < SMALL_H
            if small.any() and iou[small].max() >= 0.5:
                matched += 1
                continue
            tall = gh >= SMALL_H
            if tall.any() and contain[tall].max() >= CONTAIN_THR:
                fragment += 1
                j = np.where(tall)[0][contain[tall].argmax()]
                host_vis.append(gv[j])
                host_h.append(gh[j])
            else:
                other += 1
    out = dict(total=tot, matched_small=matched, matched_small_pct=100 * matched / max(1, tot),
               fragment_of_tall=fragment, fragment_pct=100 * fragment / max(1, tot), other=other,
               other_pct=100 * other / max(1, tot))
    if host_vis:
        out.update(host_visibility_median=float(np.median(host_vis)), host_height_median=float(
            np.median(host_h)))
    return out

def fusion_analysis(dets_path, by_img):
    raw = json.load(open(dets_path, encoding="utf-8"))
    per_img = defaultdict(list)
    for d in raw:
        x, y, w, h = d["bbox"]
        per_img[d["image_id"]].append((x, y, w, h, d["score"]))
    n_short = n_suppressible = n_true_lost = 0
    ious, ratios = ([], [])
    for img_id, lst in per_img.items():
        a = np.array(lst, dtype=float)
        x, y, w, h, s = (a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4])
        g = np.array(by_img.get(img_id, []), dtype=float)
        for i in range(len(a)):
            if h[i] >= SMALL_H:
                continue
            n_short += 1
            ix = np.maximum(0, np.minimum(x[i] + w[i], x + w) - np.maximum(x[i], x))
            iy = np.maximum(0, np.minimum(y[i] + h[i], y + h) - np.maximum(y[i], y))
            inter = ix * iy
            contain = inter / (w[i] * h[i] + 1e-09)
            iou = inter / (w[i] * h[i] + w * h - inter + 1e-09)
            cand = (contain >= CONTAIN_THR) & (s > s[i]) & (np.arange(len(a)) != i)
            if not cand.any():
                continue
            n_suppressible += 1
            j = np.where(cand)[0][contain[cand].argmax()]
            ious.append(float(iou[cand].max()))
            ratios.append(float(w[i] * h[i] / (w[j] * h[j] + 1e-09)))
            if len(g) == 0:
                continue
            gx, gy, gw, gh = (g[:, 0], g[:, 1], g[:, 2], g[:, 3])
            jx = np.maximum(0, np.minimum(x[i] + w[i], gx + gw) - np.maximum(x[i], gx))
            jy = np.maximum(0, np.minimum(y[i] + h[i], gy + gh) - np.maximum(y[i], gy))
            gi = jx * jy
            g_iou = gi / (w[i] * h[i] + gw * gh - gi + 1e-09)
            small = gh < SMALL_H
            if small.any() and g_iou[small].max() >= 0.5:
                n_true_lost += 1
    io = np.array(ious) if ious else np.zeros(1)
    ra = np.array(ratios) if ratios else np.zeros(1)
    return dict(area_ratio_median=float(np.median(ra)), area_ratio_p90=float(np.percentile(
        ra, 90)), area_ratio_p99=float(np.percentile(ra, 99)), area_ratio_max=float(
            ra.max()), share_ratio_above_nms_pct=float(
                100 * (ra >= NMS_THR).mean()), ratio_hist_counts=np.histogram(
                    ra, bins=40, range=(0.0, 1.0))[0].tolist(), ratio_hist_edges=np.histogram(
                        ra, bins=40, range=(0.0, 1.0))[1].tolist(), short_detections=n_short,
                suppressible=n_suppressible, suppressible_pct=100 * n_suppressible /
                max(1, n_short), true_small_lost=n_true_lost,
                true_small_lost_pct=100 * n_true_lost / max(1, n_suppressible),
                net_false_removed=n_suppressible - n_true_lost, part_whole_iou_median=float(
                    np.median(io)), part_whole_iou_p75=float(np.percentile(
                        io, 75)), part_whole_iou_p90=float(
                            np.percentile(io, 90)), part_whole_iou_p95=float(np.percentile(
                                io, 95)), part_whole_iou_max=float(io.max()),
                share_reaching_nms_thr_pct=float(
                    100 * (io >= NMS_THR).mean()), iou_hist_counts=np.histogram(
                        io, bins=40, range=(0.0, 1.0))[0].tolist(), iou_hist_edges=np.histogram(
                            io, bins=40, range=(0.0, 1.0))[1].tolist(), nms_threshold=NMS_THR,
                contain_threshold=CONTAIN_THR)

def gt_neighbour_iou(by_img):
    best = []
    for lst in by_img.values():
        g = np.array([e[:4] for e in lst], dtype=float)
        if len(g) < 2:
            continue
        gx, gy, gw, gh = (g[:, 0], g[:, 1], g[:, 2], g[:, 3])
        ga = gw * gh
        for i in range(len(g)):
            ix = np.maximum(0, np.minimum(gx[i] + gw[i], gx + gw) - np.maximum(gx[i], gx))
            iy = np.maximum(0, np.minimum(gy[i] + gh[i], gy + gh) - np.maximum(gy[i], gy))
            inter = ix * iy
            iou = inter / (ga[i] + ga - inter + 1e-09)
            iou[i] = 0.0
            best.append(float(iou.max()))
    b = np.array(best) if best else np.zeros(1)
    return dict(
        objects=int(len(b)), median=float(np.median(b)),
        share_above={f"{t:.2f}": float(100 * (b >= t).mean())
                     for t in (0.21, 0.3, 0.4, 0.55)}, hist_counts=np.histogram(
                         b, bins=40, range=(0.0, 1.0))[0].tolist(), hist_edges=np.histogram(
                             b, bins=40, range=(0.0, 1.0))[1].tolist())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", default="measured_results.json")
    a = ap.parse_args()
    gt, by_img = load_gt(a.ann)
    res = dict(dataset=dataset_stats(gt))
    runs = {
        "base_ov64": "decomposition_results.json", "cs_ov64": "results_cs.json",
        "cs_ov0": "results_ov0.json", "cs_ov32": "results_ov32.json",
        "cs_ov128": "results_cs128.json", "cs_ov192": "results_cs192.json",
        "nocs_ov128": "results_ov128.json", "nocs_ov192": "results_ov192.json"
    }
    res["runs"] = {}
    for key, fname in runs.items():
        p = os.path.join(a.exp, fname)
        if os.path.exists(p):
            res["runs"][key] = json.load(open(p, encoding="utf-8"))
        else:
            print(f"  ! missing {fname}, skipped ({key})")
    res["short_boxes"] = {}
    for cfg in ("whole", "grid", "adaptive"):
        p = os.path.join(a.exp, f"dets_{cfg}.json")
        if os.path.exists(p):
            res["short_boxes"][cfg] = short_box_composition(p, by_img)
    res["fusion"] = fusion_analysis(os.path.join(a.exp, "dets_grid.json"), by_img)
    res["gt_neighbour_iou"] = gt_neighbour_iou(by_img)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"saved {a.out}")
    d = res["dataset"]
    print(f"  dataset: {d['images']} frames, {d['annotations']} objects, h<{SMALL_H:.0f}px:"
          f" {d['n_small']} ({d['share_small_pct']:.2f} %)")
    f = res["fusion"]
    print(f"  fusion: {f['short_detections']} short, suppressible {f['suppressible']}, true among"
          f" them {f['true_small_lost']}; pair IoU: median {f['part_whole_iou_median']:.2f}, p95"
          f" {f['part_whole_iou_p95']:.2f}, reach the NMS threshold:"
          f" {f['share_reaching_nms_thr_pct']:.1f} %")
    print(f"  runs loaded: {len(res['runs'])}")

if __name__ == "__main__":
    main()
