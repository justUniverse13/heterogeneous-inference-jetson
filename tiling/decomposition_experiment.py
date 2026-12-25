import argparse
import contextlib
import io
import json
import os
import sys
import time
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

def effective_receptive_field(imgsz=640, max_stride=32, factor=2.0):
    return int(round(factor * max_stride))

def make_grid_tiles(w, h, tile=640, overlap=64):
    step = max(1, tile - overlap)
    xs = list(range(0, max(1, w - overlap), step))
    ys = list(range(0, max(1, h - overlap), step))
    tiles = []
    for y in ys:
        for x in xs:
            x0, y0 = (x, y)
            x1, y1 = (min(x + tile, w), min(y + tile, h))
            if x1 - x0 < tile and x1 == w:
                x0 = max(0, w - tile)
            if y1 - y0 < tile and y1 == h:
                y0 = max(0, h - tile)
            t = (x0, y0, x1, y1)
            if t not in tiles:
                tiles.append(t)
    return tiles

def information_density(img, tiles):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    out = []
    for x0, y0, x1, y1 in tiles:
        patch = mag[y0:y1, x0:x1]
        out.append(float(patch.mean()) if patch.size else 0.0)
    return out

def adaptive_tiles(img, tile=640, erf_overlap=64, keep_ratio=0.8, min_keep=1):
    h, w = img.shape[:2]
    tiles = make_grid_tiles(w, h, tile=tile, overlap=erf_overlap)
    if len(tiles) <= min_keep:
        return (tiles, tiles, [0.0] * len(tiles))
    dens = information_density(img, tiles)
    order = np.argsort(dens)[::-1]
    n_keep = max(min_keep, int(round(keep_ratio * len(tiles))))
    keep_idx = sorted(order[:n_keep].tolist())
    return ([tiles[i] for i in keep_idx], tiles, dens)

def nms(boxes, scores, iou_thr=0.55):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    x1, y1, x2, y2 = (boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3])
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = order[1:][iou <= iou_thr]
    return keep

def merge_tile_detections(per_tile, iou_thr=0.55):
    boxes, scores, classes = ([], [], [])
    for (x0, y0, _x1, _y1), b, s, c in per_tile:
        for bi, si, ci in zip(b, s, c):
            boxes.append([bi[0] + x0, bi[1] + y0, bi[2] + x0, bi[3] + y0])
            scores.append(si)
            classes.append(ci)
    if not boxes:
        return ([], [], [])
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes)
    keep_all = []
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        k = nms(boxes[idx], scores[idx], iou_thr)
        keep_all.extend(idx[k].tolist())
    keep_all = sorted(keep_all)
    return (boxes[keep_all].tolist(), scores[keep_all].tolist(), classes[keep_all].tolist())

def suppress_contained(boxes, scores, classes, thr=0.7):
    if len(boxes) == 0:
        return (boxes, scores, classes)
    b = np.asarray(boxes, dtype=np.float32)
    sc = np.asarray(scores, dtype=np.float32)
    cl = np.asarray(classes)
    area = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    keep = np.ones(len(b), dtype=bool)
    for cls in np.unique(cl):
        idx = np.where(cl == cls)[0]
        for i in idx:
            if area[i] <= 0:
                keep[i] = False
                continue
            ix = np.maximum(0.0, np.minimum(b[i, 2], b[idx, 2]) - np.maximum(b[i, 0], b[idx, 0]))
            iy = np.maximum(0.0, np.minimum(b[i, 3], b[idx, 3]) - np.maximum(b[i, 1], b[idx, 1]))
            contained = ix * iy / area[i]
            if np.any((contained >= thr) & (sc[idx] > sc[i])):
                keep[i] = False
    k = np.where(keep)[0]
    return (b[k].tolist(), sc[k].tolist(), cl[k].tolist())

def infer_whole(model, img, conf, iou, imgsz):
    r = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    b = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
    s = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0, ))
    c = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros((0, ), int)
    return (b.tolist(), s.tolist(), c.tolist(), 1)

def infer_tiled(model, img, tiles, conf, iou, imgsz):
    per_tile = []
    for x0, y0, x1, y1 in tiles:
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        r = model.predict(crop, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            per_tile.append(((x0, y0, x1, y1), [], [], []))
            continue
        per_tile.append(((x0, y0, x1, y1),
                         r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist(),
                         r.boxes.cls.cpu().numpy().astype(int).tolist()))
    b, s, c = merge_tile_detections(per_tile)
    return (b, s, c, len(tiles))

def measure_dprime(coco, images, images_dir, tile, overlap):
    gt = {}
    for a in coco.get("annotations", []):
        x, y, w, h = a["bbox"]
        gt.setdefault(a["image_id"], []).append((x, y, x + w, y + h))
    s_obj, s_bg = ([], [])
    for im in images:
        path = os.path.join(images_dir, im["file_name"])
        img = cv2.imread(path)
        if img is None:
            continue
        boxes = gt.get(im["id"], [])
        tiles = make_grid_tiles(img.shape[1], img.shape[0], tile=tile, overlap=overlap)
        dens = information_density(img, tiles)
        for (x0, y0, x1, y1), d in zip(tiles, dens):
            hit = any((not (bx1 <= x0 or bx0 >= x1 or by1 <= y0 or (by0 >= y1))
                       for bx0, by0, bx1, by1 in boxes))
            (s_obj if hit else s_bg).append(d)
    if len(s_obj) < 2 or len(s_bg) < 2:
        return None
    a, b = (np.asarray(s_obj), np.asarray(s_bg))
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return dict(dprime=float(
        (a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0, occupancy=float(
            len(s_obj) / (len(s_obj) + len(s_bg))), n_tiles_total=int(len(s_obj) + len(s_bg)))

def run(args):
    from ultralytics import YOLO

    coco = json.load(open(args.ann, encoding="utf-8"))
    images = coco["images"]
    cat_ids = sorted({c["id"] for c in coco["categories"]})
    print(f"Dataset: {len(images)} images, {len(cat_ids)} classes")
    model = YOLO(args.model)
    erf = effective_receptive_field(args.imgsz, args.max_stride, args.erf_factor)
    print(f"Effective receptive field -> overlap {erf} px")
    configs = {"whole": None, "grid": dict(adaptive=False), "adaptive": dict(adaptive=True)}
    summary = {}
    for name, cfg in configs.items():
        dets, tile_counts, times = ([], [], [])
        n_dropped = 0
        n_suppressed = 0
        for im in images:
            path = os.path.join(args.images, im["file_name"])
            img = cv2.imread(path)
            if img is None:
                continue
            t0 = time.perf_counter()
            if cfg is None:
                b, s, c, n = infer_whole(model, img, args.conf, args.iou, args.imgsz)
            else:
                if cfg["adaptive"]:
                    tiles, _all_tiles, _dens = adaptive_tiles(
                        img, tile=args.tile, erf_overlap=erf, keep_ratio=args.keep_ratio)
                else:
                    tiles = make_grid_tiles(img.shape[1], img.shape[0], tile=args.tile,
                                            overlap=args.grid_overlap)
                b, s, c, n = infer_tiled(model, img, tiles, args.conf, args.iou, args.imgsz)
            if args.suppress_contained > 0:
                n_before = len(b)
                b, s, c = suppress_contained(b, s, c, args.suppress_contained)
                n_suppressed += n_before - len(b)
            times.append((time.perf_counter() - t0) * 1000)
            tile_counts.append(n)
            for bi, si, ci in zip(b, s, c):
                if int(ci) != args.person_class:
                    n_dropped += 1
                    continue
                dets.append({
                    "image_id": im["id"], "category_id": int(cat_ids[0]), "bbox": [
                        bi[0], bi[1], bi[2] - bi[0], bi[3] - bi[1]
                    ], "score": float(si), "yolo_cls": int(ci)
                })
        out = f"dets_{name}{args.tag}.json"
        json.dump(dets, open(out, "w"), ensure_ascii=False)
        summary[name] = {
            "detections": len(dets), "dropped_non_person": n_dropped,
            "suppressed_contained": n_suppressed, "mean_tiles_per_image": float(
                np.mean(tile_counts)), "mean_time_ms": float(np.mean(times)),
            "p95_time_ms": float(np.percentile(times, 95)), "dets_file": out
        }
        print(
            f"  {name:9s} tiles/frame {summary[name]['mean_tiles_per_image']:5.2f}   time"
            f" {summary[name]['mean_time_ms']:7.1f} ms   detections {len(dets)}   non-pedestrians"
            f" dropped {n_dropped}   contained suppressed {n_suppressed}")
    dp = measure_dprime(coco, images, args.images, args.tile, erf)
    if dp:
        summary["selector"] = dp
        print(f"\n  measured d′ of the gradient proxy: {dp['dprime']:.2f}   tile occupancy:"
              f" {dp['occupancy']:.2f}   ({dp['n_tiles_total']} tiles)")
        print("  (compared with the d′ curves of the model)")
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        gt = COCO(args.ann)
        print("\n" + "=" * 78)
        print(f"{'configuration':<12}{'mAP@.5:.95':>12}{'mAP@.5':>10}{'AP_small(area)':>17}"
              f"{'tiles/frame':>13}{'time, ms':>10}")
        print("=" * 78)
        for name in configs:
            dt = gt.loadRes(summary[name]["dets_file"])
            ev = COCOeval(gt, dt, "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            st = ev.stats
            summary[name].update(mAP=float(st[0]), mAP50=float(st[1]), AP_small=float(st[3]))
            print(f"{name:<12}{st[0]:>12.4f}{st[1]:>10.4f}{st[3]:>17.4f}"
                  f"{summary[name]['mean_tiles_per_image']:>13.2f}"
                  f"{summary[name]['mean_time_ms']:>10.1f}")
        print("=" * 78)
        sh, mh = (args.small_height, args.medium_height)
        gt_h = COCO(args.ann)
        for ann in gt_h.dataset["annotations"]:
            ann["area"] = ann["bbox"][3]**2
        gt_h.createIndex()
        print(f"\nAP by box height (bands: h<{sh:.0f}px, {sh:.0f}-{mh:.0f}px, h>{mh:.0f}px)")
        print("-" * 78)
        print(f"{'configuration':<12}{'AP h<' + str(int(sh)):>14}"
              f"{'AP ' + str(int(sh)) + '-' + str(int(mh)):>14}{'AP h>' + str(int(mh)):>14}"
              f"{'AR h<' + str(int(sh)):>14}")
        print("-" * 78)
        for name in configs:
            dt_h = gt_h.loadRes(summary[name]["dets_file"])
            for ann in dt_h.dataset["annotations"]:
                ann["area"] = ann["bbox"][3]**2
            dt_h.createIndex()
            ev_h = COCOeval(gt_h, dt_h, "bbox")
            ev_h.params.areaRng = [[0, 10000000000.0], [0, sh**2], [sh**2, mh**2],
                                   [mh**2, 10000000000.0]]
            ev_h.params.areaRngLbl = ["all", "small", "medium", "large"]
            ev_h.evaluate()
            ev_h.accumulate()
            with contextlib.redirect_stdout(io.StringIO()):
                ev_h.summarize()
            st_h = ev_h.stats
            summary[name].update(AP_h_small=float(st_h[3]), AP_h_medium=float(
                st_h[4]), AP_h_large=float(st_h[5]), AR_h_small=float(st_h[9]),
                                 small_height_px=sh, medium_height_px=mh)
            print(f"{name:<12}{st_h[3]:>14.4f}{st_h[4]:>14.4f}{st_h[5]:>14.4f}{st_h[9]:>14.4f}")
        print("-" * 78)
        g, a = (summary["grid"], summary["adaptive"])
        red = 100 * (1 - a["mean_tiles_per_image"] / g["mean_tiles_per_image"])
        print(f"\nadaptive vs grid: tiles reduced by {red:.1f} %, ΔmAP@.5:.95 ="
              f" {a['mAP'] - g['mAP']:+.4f}, ΔAP(h<{sh:.0f}) ="
              f" {a['AP_h_small'] - g['AP_h_small']:+.4f}")
        w = summary["whole"]
        print(f"adaptive vs whole: ΔmAP@.5:.95 = {a['mAP'] - w['mAP']:+.4f}, ΔAP(h<{sh:.0f}) ="
              f" {a['AP_h_small'] - w['AP_h_small']:+.4f}")
        print(f"grid vs whole:     ΔmAP@.5:.95 = {g['mAP'] - w['mAP']:+.4f}, ΔAP(h<{sh:.0f}) ="
              f" {g['AP_h_small'] - w['AP_h_small']:+.4f}")
    except ImportError:
        print("\npycocotools is not installed: mAP is not computed, dets_*.json files are saved.")
    json.dump(summary, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\nSummary: {args.out}")

def self_test():
    assert cv2 is not None, "opencv is required"
    print("Self-test of geometry and detection merging\n")
    erf = effective_receptive_field()
    print(f"  ERF -> overlap: {erf} px")
    assert erf == 64
    tiles = make_grid_tiles(1920, 1080, tile=640, overlap=erf)
    print(f"  grid 1920x1080: {len(tiles)} tiles")
    assert all((0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1080
                for x0, y0, x1, y1 in tiles)), "tile exceeds the frame"
    cover = np.zeros((1080, 1920), np.uint8)
    for x0, y0, x1, y1 in tiles:
        cover[y0:y1, x0:x1] = 1
    print(f"  frame coverage: {100 * cover.mean():.1f} %")
    assert cover.mean() > 0.999, "grid does not cover the frame"
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:, 960:] = np.random.randint(0, 255, (1080, 960, 3), dtype=np.uint8)
    kept, allt, dens = adaptive_tiles(img, tile=640, erf_overlap=erf, keep_ratio=0.8)
    print(f"  adaptive selection: {len(kept)} of {len(allt)}"
          f" ({100 * (1 - len(kept) / len(allt)):.0f} % dropped)")
    assert len(kept) < len(allt)
    cx = [(x0 + x1) / 2 for x0, _, x1, _ in kept]
    share_right = sum((c > 960 for c in cx)) / len(cx)
    print(f"  share of kept tiles in the textured half: {100 * share_right:.0f} %")
    assert share_right > 0.5, "selection does not prefer dense areas"
    per_tile = [((0, 0, 640, 640), [[600, 300, 636, 340]], [0.9], [0]),
                ((576, 0, 1216, 640), [[24, 300, 60, 340]], [0.88], [0])]
    b, s, c = merge_tile_detections(per_tile)
    print(f"  duplicates merged at the border: {len(per_tile)} detections -> {len(b)}")
    assert len(b) == 1, "duplicate at the tile border is not suppressed"
    assert abs(b[0][0] - 600) < 1e-06
    per_tile2 = [((0, 0, 640, 640), [[600, 300, 636, 340]], [0.9], [0]),
                 ((0, 0, 640, 640), [[600, 300, 636, 340]], [0.8], [1])]
    b2, _, _ = merge_tile_detections(per_tile2)
    assert len(b2) == 2, "NMS must not merge different classes"
    print(f"  different classes are not merged: {len(b2)} detections kept")
    print("\nAll checks passed.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--ann")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--grid-overlap", type=int, default=64)
    ap.add_argument("--keep-ratio", type=float, default=0.8)
    ap.add_argument("--max-stride", type=int, default=32)
    ap.add_argument("--erf-factor", type=float, default=2.0)
    ap.add_argument("--small-height", type=float, default=64.0)
    ap.add_argument("--medium-height", type=float, default=128.0)
    ap.add_argument("--person-class", type=int, default=0)
    ap.add_argument("--suppress-contained", type=float, default=0.0)
    ap.add_argument("--out", default="decomposition_results.json")
    ap.add_argument("--tag", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.images or not args.ann:
        ap.error("--images and --ann are required (or --self-test)")
    run(args)

if __name__ == "__main__":
    main()
