import argparse, collections, csv, datetime, glob, math, os, re, statistics as st, sys

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

def rd(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(math.ceil(q * len(v))) - 1))] if v else float("nan")

def one(run, D, settle, skip=()):
    cap = {}
    for f in glob.glob(os.path.join(run, "frames_src*.csv")):
        src = os.path.basename(f)[len("frames_src"):-4]
        if src in skip:
            continue
        for r in rd(f):
            if r["passed"] == "1":
                cap[src, int(r["frame"])] = float(r["t_capture"])
    if not cap:
        return None
    res, node_s, states, dup = ({}, collections.defaultdict(list), collections.defaultdict(list),
                                0)
    share = collections.Counter()
    fwd, back = ({}, {})
    for sub in ("", "c1", "c2"):
        p = os.path.join(run, sub, "frames_coord.csv")
        if os.path.exists(p):
            for r in rd(p):
                k = (r["src"], int(r["frame"]))
                ok = r["decision"] == "send" and r["t_result"]
                if ok:
                    dup += k in res and res[k][0] == "ok"
                    res[k] = ("ok", float(r["lat_e2e_ms"]), r["node"], r.get("probe") == "1")
                    node_s[r["node"]].append(float(r["infer_ms"]))
                    share[r["node"]] += 1
                    if sub != "c2":
                        n, ar = (r["node"], float(r["t_agent_recv"]))
                        fwd[n] = min(fwd.get(n, 1e18), ar - float(r["t_coord_recv"]))
                        back[n] = min(back.get(n, 1e18), float(r["t_result"]) - float(r["t_end"]))
                elif k not in res:
                    res[k] = (r["decision"], None, r["node"], False)
        p = os.path.join(run, sub, "states.csv")
        if os.path.exists(p):
            for r in rd(p):
                states[r["node"]].append(float(r["s_hat"]))
    t0, t1 = (min(cap.values()), max(cap.values()))

    def win(a, b, tag=""):
        ks = [k for k, t in cap.items() if a <= t < b]
        n = len(ks)
        d = collections.Counter((res.get(k, ("missing", ))[0] for k in ks))
        lat = [res[k][1] for k in ks if res.get(k, ("", ))[0] == "ok"]
        on = sum((x <= D for x in lat))
        adm = n - d["reject"] - d["missing"]
        dur = max(1e-09, (b - a) / 1000)
        o = dict(captured=n, offered_fps=n / dur, processed=len(lat), rejected=d["reject"],
                 lost=d["lost"], missing=d["missing"], ontime_all=100 * on / max(1, n),
                 ontime_adm=100 * on / max(1, adm), goodput=on / dur, throughput=len(lat) / dur,
                 lat_p50=pct(lat, 0.5), lat_p95=pct(lat, 0.95), lat_p99=pct(lat, 0.99))
        return {tag + k: round(v, 3) if isinstance(v, float) else v for k, v in o.items()}

    name = os.path.basename(run.rstrip("/\\"))
    m = re.search("_s(\\d+)$", name)
    out = dict(run=name, rule=re.sub("_s\\d+$", "", name), seed=int(m.group(1)) if m else 0,
               **win(t0, t1 + 1))
    out["probes"] = sum((1 for v in res.values() if v[3]))
    out["duplicates"] = dup
    for n in sorted(set(node_s) | set(states)):
        v = node_s[n]
        out["share_" + n] = round(share[n] / max(1, sum(share.values())), 4)
        out["s_mean_" + n] = round(st.fmean(v), 3) if v else ""
        out["s_med_" + n] = round(st.median(v), 3) if v else ""
        out["s_max_" + n] = round(max(v), 1) if v else ""
        out["shat_max_" + n] = round(max(states[n]), 2) if states[n] else ""
        out["shat_last_" + n] = round(states[n][-1], 2) if states[n] else ""
        out["clk_" + n] = round((fwd[n] - back[n]) / 2, 2) if n in fwd else ""
    ev = None
    for f in ("event.txt", "kill.log"):
        p = os.path.join(run, f)
        if ev is None and os.path.exists(p):
            txt = open(p, encoding="utf-8").read()
            m = re.search("t_ms=(\\d+)", txt)
            try:
                ev = (float(m.group(1)) if m else
                      datetime.datetime.fromisoformat(txt.split()[0]).timestamp() * 1000)
            except (ValueError, IndexError):
                ev = None
    if ev and t0 < ev < t1:
        out["event_s"] = round((ev - t0) / 1000, 2)
        out.update(win(t0, ev, "pre_"))
        out.update(win(ev, t1 + 1, "post_"))
        out.update(win(ev + settle * 1000, t1 + 1, "post2_"))
    return out

def paired_interval(d):
    m = st.fmean(d)
    h = T975.get(len(d) - 1, 1.96) * st.stdev(d) / math.sqrt(len(d))
    return (m, m - h, m + h)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--deadline", type=float, default=100.0)
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--out", default="per_run.csv")
    ap.add_argument("--pair", nargs=3, metavar=("CSV", "A", "B"))
    ap.add_argument("--skip-src", default="")
    ap.add_argument("--metric", default="ontime_all")
    a = ap.parse_args()
    if a.pair:
        rows = rd(a.pair[0])
        g = {
            q: {r["seed"]: float(r[a.metric]) for r in rows if r["rule"] == q} for q in a.pair[1:]
        }
        A, B = (g[q] for q in a.pair[1:])
        seeds = sorted(set(A) & set(B))
        if len(seeds) < 2:
            sys.exit(f"common seeds {len(seeds)}; rules in the file:"
                     f" {sorted({r['rule'] for r in rows})}")
        d = [A[s] - B[s] for s in seeds]
        m, low, high = paired_interval(d)
        print(
            f"{a.metric}: {a.pair[1]} minus {a.pair[2]}, seeds {len(d)}: {m:.2f}, 95 %"
            f" CI from {low:.2f} to {high:.2f}")
        return
    runs = sorted({
        os.path.dirname(p)
        for p in glob.glob(os.path.join(a.root, "**", "frames_src*.csv"), recursive=True)
    })
    rows = [r for r in (one(x, a.deadline, a.settle, a.skip_src.split(",")) for x in runs) if r]
    if not rows:
        sys.exit("no runs found")
    cols = list(dict.fromkeys((k for r in rows for k in r)))
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    g = collections.defaultdict(list)
    for r in rows:
        g[r["rule"]].append(r)
    keys = ["offered_fps", "ontime_all", "ontime_adm", "goodput", "lat_p95"
            ] + (["post2_ontime_all", "post2_ontime_adm"] if "post2_ontime_all" in cols else [])
    print("rule | runs | " + " | ".join(keys))
    for q in sorted(g):
        v = g[q]
        f = lambda k: [float(r[k]) for r in v if r.get(k) not in (None, "")]
        print(
            q, "|", len(v), "|", " | ".join(((f"{st.fmean(x):.1f} ± {st.stdev(x):.1f}" if len(
                (x := f(k))) > 1 else f"{x[0]:.1f}" if x else "") for k in keys)))
    for r in rows:
        if r["missing"] > 0.02 * r["captured"] or r["duplicates"]:
            print("WARNING", r["run"], "no result for", r["missing"], "frames, duplicates",
                  r["duplicates"])
    print("saved", a.out, "runs", len(rows))

if __name__ == "__main__":
    main()
