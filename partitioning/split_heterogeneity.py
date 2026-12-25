import json

d = json.load(open("split_points.json"))
rows = d["rows"]
L = 0.3
KiB = 1024

def analyze(TN1, TN2, B=900, mode="seq"):
    Tref = min(TN1, TN2)
    best = None
    nfeas = 0
    for r in rows:
        a = r["alpha"]
        dt = r["d_bytes"]
        Tpre = a * TN1
        Tsuf = (1 - a) * TN2
        if Tpre >= Tref:
            continue
        if mode == "seq":
            tau = Tref - Tsuf - L
        else:
            if Tsuf >= Tref:
                continue
            tau = Tref - L
        if tau <= 0:
            continue
        req = dt * 8 / (tau * 0.001) / 1000000.0
        if req < B:
            nfeas += 1
        if best is None or req < best[0]:
            best = (req, r["cut_after"])
    return (Tref, nfeas, best)

sc = [("Homogeneous", 7.94, 7.94), ("Moderate heterogeneity", 15, 7.94),
      ("High heterogeneity", 30, 7.94), ("Reverse direction (moderate)", 7.94, 15),
      ("Reverse direction (high)", 7.94, 30)]
res = []
for name, a, b in sc:
    for mode in ["seq", "overlap"]:
        Tref, n, best = analyze(a, b, mode=mode)
        res.append(
            dict(name=name, TN1=a, TN2=b, mode=mode, Tref=Tref, n900=n,
                 Bmin=None if not best else best[0], k=None if not best else best[1]))
        print(f"{name:30s} {mode:8s} Tref={Tref} n@900={n}"
              f" Bmin={('none' if not best else f'{best[0] / 1000:.2f} Gbit/s k={best[1]}')}")
print("overlap bound L=0:", 900000000.0 / 8 * 0.00794 / KiB, " with L:",
      900000000.0 / 8 * (7.94 - 0.3) * 0.001 / KiB)
import numpy as np

curve = []
for r in np.exp(np.linspace(np.log(0.25), np.log(4), 61)):
    TN1, TN2 = (7.94 * r, 7.94) if r >= 1 else (7.94, 7.94 / r)
    o = {}
    for mode in ["seq", "overlap"]:
        _, _, best = analyze(TN1, TN2, mode=mode)
        o[mode] = None if not best else best[0]
    curve.append(dict(r=float(r), TN1=TN1, TN2=TN2, **o))
json.dump(dict(scenarios=res, curve=curve), open("hetero.json", "w"), ensure_ascii=False,
          indent=1)
for c in curve[::10]:
    print(round(c["r"], 3), c["seq"] and round(c["seq"] / 1000, 2), c["overlap"]
          and round(c["overlap"] / 1000, 2))
