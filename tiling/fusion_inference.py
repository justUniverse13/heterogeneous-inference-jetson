import gzip
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, ultralytics
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--package-dir", default=".")
ap.add_argument("--images", default="datasets/MOT20")
ap.add_argument("--out", default="data/fusion")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.package_dir)
from decomposition_experiment import make_grid_tiles

coco = json.load(open(Path(a.package_dir) / "dts_a" / "instances_all.json", encoding="utf-8"))
images = [im for im in coco["images"] if (Path(a.images) / im["file_name"]).exists()]
if a.limit:
    images = images[:a.limit]
elif len(images) != 895:
    sys.exit(f"found {len(images)} frames of 895, check --images")
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
print("GPU:", gpu, "| ultralytics", ultralytics.__version__, "| torch", torch.__version__)
if gpu == "none" and (not a.limit):
    sys.exit("GPU is not visible")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
model = YOLO(str(Path(a.package_dir) / "yolov8s.pt"))

def boxes(img, imgsz, max_det):
    r = model.predict(img, conf=0.25, iou=0.7, imgsz=imgsz, max_det=max_det,
                      verbose=False)[0].boxes
    b = np.concatenate(
        [r.xyxy.cpu().numpy(),
         r.conf.cpu().numpy()[:, None],
         r.cls.cpu().numpy()[:, None]], 1)
    return [[round(float(v), 4) for v in q[:4]] + [float(q[4]), int(q[5])] for q in b]

for name in ("grid", "native", "v1920"):
    res, ts = ([], [])
    for w in (640, ) if name == "grid" else (1184, 1664, 1920):
        for _ in range(5):
            model.predict(np.zeros((w, w, 3), np.uint8), imgsz=w, verbose=False)
    t_all = time.time()
    for k, im in enumerate(images):
        img = cv2.imread(str(Path(a.images) / im["file_name"]))
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        if name == "grid":
            parts = [
                dict(tile=t, b=boxes(img[t[1]:t[3], t[0]:t[2]], 640, 300))
                for t in make_grid_tiles(w, h)
            ]
        else:
            parts = [
                dict(tile=(0, 0, w, h), b=boxes(
                    img, 1920 if name == "v1920" else -(-max(w, h) // 32) * 32, 1000))
            ]
        ts.append((time.perf_counter() - t0) * 1000)
        res.append(
            dict(image_id=im["id"], sequence=im["sequence"], ms=round(ts[-1], 3), parts=parts))
        if (k + 1) % 100 == 0:
            print(f"  {name}: {k + 1} / {len(images)}", flush=True)
    json.dump(
        dict(mode=name, gpu=gpu, ultralytics=ultralytics.__version__, torch=torch.__version__,
             images=res), gzip.open(out / f"boxes_{name}.json.gz", "wt"))
    n = sum((q[5] == 0 for r in res for p in r["parts"] for q in p["b"]))
    print(
        f"{name}: frames {len(res)}, person boxes {n}, mean time {np.mean(ts):.1f} ms, total"
        f" {time.time() - t_all:.0f} s", flush=True)
print("Inference finished, files in", out)
