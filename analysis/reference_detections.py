import csv, sys, time
from pathlib import Path
from ultralytics import YOLO

root = Path(sys.argv[1])
weights = sys.argv[2]
out = Path(sys.argv[3])
model = YOLO(weights)
t0 = time.time()
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seq", "frame", "x1", "y1", "x2", "y2", "conf"])
    for seq in ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]:
        n = 0
        for r in model.predict(str(root / seq / "img1"), stream=True, classes=[0], conf=0.25,
                               iou=0.45, imgsz=640, half=True, verbose=False):
            fr = int(Path(r.path).stem)
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                w.writerow([
                    seq, fr,
                    round(x1, 1),
                    round(y1, 1),
                    round(x2, 1),
                    round(y2, 1),
                    round(c, 4)
                ])
            n += 1
        print(f"{seq}: {n} frames, {time.time() - t0:.0f} s", flush=True)
