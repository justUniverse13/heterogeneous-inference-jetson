import csv, glob, os, re, sys
from collections import defaultdict

root = sys.argv[1]
acc = defaultdict(list)
for run in sorted(glob.glob(os.path.join(root, "proposed_ours_th*_s*"))):
    th = re.search("_th([0-9.]+)_", os.path.basename(run)).group(1)
    for f in glob.glob(os.path.join(run, "frames_src*.csv")):
        src = os.path.basename(f)[len("frames_src"):-4]
        rows = list(csv.DictReader(open(f)))
        if rows:
            acc[th, src].append(sum((int(r["passed"]) for r in rows)) / len(rows))
by_th = defaultdict(dict)
for (th, src), v in acc.items():
    by_th[th][src] = sum(v) / len(v)
for th, d in sorted(by_th.items()):
    p = os.path.join(root, f"puni_theta{th}.txt")
    with open(p, "w") as fh:
        for src, val in sorted(d.items()):
            fh.write(f"{src} {val:.4f}\n")
    print(p, d)
if not by_th:
    sys.exit("no proposed_ours_th* runs found")
