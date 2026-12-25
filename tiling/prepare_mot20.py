import argparse
import configparser
import json
import os
import random
from collections import Counter

KEEP_CLASS = 1
CATEGORIES = {1: "pedestrian"}

def read_seqinfo(seq_dir):
    ini = os.path.join(seq_dir, "seqinfo.ini")
    w = h = None
    if os.path.exists(ini):
        cp = configparser.ConfigParser()
        cp.read(ini)
        if cp.has_section("Sequence"):
            w = cp.getint("Sequence", "imWidth", fallback=None)
            h = cp.getint("Sequence", "imHeight", fallback=None)
    return (w, h)

def read_gt(path):
    per_frame = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = [q for q in line.replace(",", " ").split() if q]
            if len(p) < 6:
                continue
            try:
                fr = int(float(p[0]))
                tid = int(float(p[1]))
                x, y, w, h = (float(p[i]) for i in range(2, 6))
            except ValueError:
                continue
            conf = float(p[6]) if len(p) > 6 else 1.0
            cls = int(float(p[7])) if len(p) > 7 else KEEP_CLASS
            vis = float(p[8]) if len(p) > 8 else 1.0
            if conf <= 0 or cls != KEEP_CLASS or w <= 0 or (h <= 0):
                continue
            per_frame.setdefault(fr, []).append(
                dict(bbox=[x, y, w, h], track_id=tid, visibility=vis))
    return per_frame

def build(args):
    random.seed(args.seed)
    train_root = os.path.join(args.root, "train")
    if not os.path.isdir(train_root):
        raise SystemExit(f"not found: {train_root}, check --root")
    seqs = sorted((d for d in os.listdir(train_root)
                   if os.path.isdir(os.path.join(train_root, d))))
    print(f"Sequences found: {len(seqs)} -> {seqs}")
    images, anns = ([], [])
    img_id, ann_id = (1, 1)
    bands = Counter()
    per_seq = {}
    for seq in seqs:
        sdir = os.path.join(train_root, seq)
        gt_path = os.path.join(sdir, "gt", "gt.txt")
        img_dir = os.path.join(sdir, "img1")
        if not (os.path.exists(gt_path) and os.path.isdir(img_dir)):
            print(f"  ! {seq}: gt/img1 is missing, skipped")
            continue
        W, H = read_seqinfo(sdir)
        gt = read_gt(gt_path)
        frames = sorted(gt.keys())[::args.stride]
        kept = 0
        for fr in frames:
            fname = f"{fr:06d}.jpg"
            rel = os.path.join("train", seq, "img1", fname).replace("\\", "/")
            full = os.path.join(img_dir, fname)
            if not os.path.exists(full):
                continue
            if W is None or H is None:
                import cv2

                im = cv2.imread(full)
                if im is None:
                    continue
                H, W = im.shape[:2]
            objs = [
                o for o in gt[fr]
                if o["bbox"][2] >= args.min_box and o["bbox"][3] >= args.min_box and (
                    o["visibility"] >= args.min_vis)
            ]
            if not objs:
                continue
            images.append(
                dict(id=img_id, file_name=rel, width=W, height=H, sequence=seq, frame=fr))
            for o in objs:
                x, y, w, h = o["bbox"]
                area = w * h
                bands["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
                anns.append(
                    dict(id=ann_id, image_id=img_id, category_id=1, bbox=[x, y, w, h], area=area,
                         iscrowd=0, track_id=o["track_id"], visibility=o["visibility"]))
                ann_id += 1
            per_seq.setdefault(seq, []).append(img_id)
            img_id += 1
            kept += 1
        print(f"  {seq}: {W}x{H}, frames taken {kept}")
    if not images:
        raise SystemExit("no frames selected, check --stride/--min-vis")
    seq_names = sorted(per_seq.keys())
    random.shuffle(seq_names)
    n = len(seq_names)
    if n >= 4:
        val_seqs = {seq_names[0]}
        test_seqs = {seq_names[1]}
    elif n == 3:
        val_seqs, test_seqs = ({seq_names[0]}, {seq_names[1]})
    else:
        val_seqs, test_seqs = (set(), {seq_names[-1]})
    split_of = {}
    for s, ids in per_seq.items():
        sp = "val" if s in val_seqs else "test" if s in test_seqs else "train"
        for i in ids:
            split_of[i] = sp
    os.makedirs(args.out, exist_ok=True)
    cats = [dict(id=1, name="pedestrian", supercategory="person")]
    counts = {}
    for sp in ("train", "val", "test"):
        keep = {im["id"] for im in images if split_of[im["id"]] == sp}
        doc = dict(
            info=dict(seed=args.seed, stride=args.stride, min_box=args.min_box,
                      min_visibility=args.min_vis, split_unit="sequence"), images=[
                          im for im in images if im["id"] in keep
                      ], annotations=[a for a in anns if a["image_id"] in keep], categories=cats)
        p = os.path.join(args.out, f"instances_{sp}.json")
        json.dump(doc, open(p, "w"), ensure_ascii=False)
        seqs_in = sorted({im["sequence"] for im in doc["images"]})
        counts[sp] = dict(images=len(doc["images"]), annotations=len(doc["annotations"]),
                          sequences=seqs_in)
        print(f"  -> {sp}: {len(doc['images'])} frames, {len(doc['annotations'])} objects,"
              f" sequences {seqs_in}")
    total = max(1, sum(bands.values()))
    print("\nSize distribution (COCO definition):")
    for b in ("small", "medium", "large"):
        print(f"  {b:7s} {bands[b]:7d}  ({100 * bands[b] / total:5.1f} %)")
    small_share = 100 * bands["small"] / total
    print()
    if small_share < 40:
        print(f"  WARNING: share of small = {small_share:.1f} % < 40 %.")
        print("  The effect of decomposition will be weak. Reduce --min-vis")
        print("  or use denser sequences.")
    else:
        print(f"  Share of small = {small_share:.1f} %, enough for decomposition.")
    json.dump(
        dict(counts=counts, size_bands=dict(bands), seed=args.seed,
             stride=args.stride, small_share_pct=small_share),
        open(os.path.join(args.out, "dts_a_stats.json"), "w"), indent=2)
    print(f"\nStatistics: {os.path.join(args.out, 'dts_a_stats.json')}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="./dts_a")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--min-box", type=float, default=4.0)
    ap.add_argument("--min-vis", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20260914)
    build(ap.parse_args())

if __name__ == "__main__":
    main()
