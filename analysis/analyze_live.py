import csv, glob, json, math, os, re, statistics as st, sys

R = sys.argv[1] if len(sys.argv) > 1 else "runs_live"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
Z, D, T = (json.load(open(R + "/shifts.json")), 60.0, 1000 / 6.2)
P, B = ({}, [])
for d in sorted(glob.glob(R + "/*_s*")):
    if not os.path.isdir(d):
        continue
    k, s = re.match("(.+)_s(\\d+)$", os.path.basename(d)).groups()
    fs = glob.glob(d + "/frames_src*.csv")
    if (len(fs) < 4
            or "coordinator finished" not in open(d + "/coord.log", encoding="utf-8").read()):
        print("WARNING: incomplete run is not included:", d)
        continue
    t0 = float(open(d + "/t0_ms.txt").read())
    C = {(q["src"], q["frame"]): q for q in csv.DictReader(open(d + "/frames_coord.csv"))}
    ok, n, lat, prep, rejected, send_error = ([0] * 6, [0] * 6, [], [], 0, [])
    for f in fs:
        src = re.search("frames_src(.+)\\.csv", f).group(1)
        v = list(csv.DictReader(open(f)))
        nb = -(-len(v) // 6)
        for q in v:
            i = int(q["frame"])
            b = i // nb
            c = C.get((src, q["frame"]))
            l = float(c["lat_e2e_ms"]) if c and c["lat_e2e_ms"] else None
            n[b] += 1
            ok[b] += l is not None and l <= D
            rejected += c is not None and c["decision"] == "reject"
            if l is not None:
                lat.append(l)
            prep.append(float(q["filter_ms"] or 0))
            send_error.append(float(q["t_capture"]) - (t0 + (i + b) * T + Z[s][src][b]))
    lat.sort()
    send_error.sort()
    P[k, int(s)] = dict(method=k, seed=int(s), n=sum(n), no_record=sum(n) - len(C),
                        in_time=100 * sum(ok) / sum(n), rejected=100 * rejected / sum(n),
                        p50=st.median(lat), p95=lat[int(
                            0.95 * (len(lat) - 1))], preparation=st.median(prep),
                        send_error_p50=st.median(send_error), send_error_p99=send_error[int(
                            0.99 * (len(send_error) - 1))])
    B += [
        dict(method=k, seed=int(s), interval=b, in_time=100 * ok[b] / n[b], **{
            "shift_" + x: Z[s][x][b] for x in Z[s]
        }) for b in range(6) if n[b]
    ]
if not P:
    sys.exit("no runs in " + R)
for f, v in ((R + "/per_run.csv", list(P.values())), (R + "/intervals.csv", B)):
    with open(f, "w", newline="") as h:
        w = csv.DictWriter(h, v[0].keys())
        w.writeheader()
        w.writerows(({a: round(b, 3) if isinstance(b, float) else b for a, b in q.items()}
                     for q in v))
print("method | seeds | in time, % (mean ± SD over runs) | by seed | median / p95, ms |"
      " preparation, ms | rejected, % | send error p50 / p99, ms")
for k in ("ready_tiles", "live_tiles", "whole_prep4"):
    v = [P[q] for q in sorted(P) if q[0] == k]
    if v:
        m = lambda a: st.fmean((q[a] for q in v))
        print(
            k, len(v), f"{m('in_time'):.1f} ±"
            f" {(st.stdev((q['in_time'] for q in v)) if len(v) > 1 else 0):.1f}", " / ".join(
                (f"{q['in_time']:.0f}" for q in v)), f"{m('p50'):.0f} / {m('p95'):.0f}",
            f"{m('preparation'):.1f}", f"{m('rejected'):.1f}",
            f"{m('send_error_p50'):.1f} / {m('send_error_p99'):.1f}", sep=" | ")
print("\nPaired differences over runs, p.p. (95 % interval). Main comparison: live_tiles minus"
      " whole_prep4")
for a, b in (("live_tiles", "whole_prep4"), ("live_tiles", "ready_tiles"), ("ready_tiles",
                                                                            "whole_prep4")):
    z = sorted((s for k, s in P if k == a and (b, s) in P))
    if len(z) < 2:
        continue
    r = [P[a, s]["in_time"] - P[b, s]["in_time"] for s in z]
    m, h = (st.fmean(r), T95[len(z) - 1] * st.stdev(r) / math.sqrt(len(z)))
    x = {(q["method"], q["seed"], q["interval"]): q["in_time"] for q in B}
    e = [
        x[a, s, p] - x[b, s, p] for s in z for p in range(6) if (a, s, p) in x and (b, s, p) in x
    ]
    print(
        f"{a} minus {b}: {m:.1f} ({m - h:.1f}; {m + h:.1f}), seeds {len(z)}" +
        ("" if (m - h) * (m + h) > 0 else "; no difference detected"),
        f"| intervals {len(e)}: {a} better in {sum((q > 1 for q in e))}, worse in"
        f" {sum((q < -1 for q in e))}, equal (within 1 p.p.) in {sum((abs(q) <= 1 for q in e))}")
