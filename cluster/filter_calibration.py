import sys, csv, time
from pathlib import Path
import cv2, numpy as np
from trt_runner import TRTDetector

frames = sorted(Path(sys.argv[1]).glob("*.jpg"))
det = TRTDetector(sys.argv[2], classes=(0, ))
mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
t0 = time.time()
with open(sys.argv[3], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "file", "fg_frac", "o"])
    for i, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        h, wd = img.shape[:2]
        small = cv2.resize(img, (640, int(round(h * 640 / wd))), interpolation=cv2.INTER_AREA)
        fg = mog.apply(small)
        w.writerow([
            i, fp.name, f"{np.count_nonzero(fg) / fg.size:.5f}", f"{det.max_conf(img):.4f}"
        ])
print(f"{sys.argv[3]}: {len(frames)} frames, {time.time() - t0:.0f} s")
