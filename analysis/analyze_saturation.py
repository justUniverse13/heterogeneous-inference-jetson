import csv, glob, os, re, statistics as st, collections

D = 100.0
out = []
nodes = ["nx1", "nx2", "nx3", "nx4", "nano1"]
for run in sorted(glob.glob("x/runs_sat_fps*/*_cap8_*")):
    fps = int(re.search("fps(\\d+)", run).group(1))
    pol = "RR" if "round_robin" in run else "EF"
    seed = int(run[-1])
    cap = 0
    tmin = 1e30
    tmax = 0
    for f in glob.glob(run + "/frames_src*.csv"):
        for r in csv.DictReader(open(f)):
            cap += 1
            t = float(r["t_capture"])
            tmin = min(tmin, t)
            tmax = max(tmax, t)
    dur = (tmax - tmin) / 1000
    rows = list(csv.DictReader(open(run + "/frames_coord.csv")))
    dec = collections.Counter((r["decision"] for r in rows))
    done = [r for r in rows if r["decision"] == "send" and r["t_result"]]
    lat = [float(r["lat_e2e_ms"]) for r in done]
    ont = sum((l <= D for l in lat))
    inf = collections.defaultdict(list)
    cnt = collections.Counter()
    for r in done:
        cnt[r["node"]] += 1
        if r["infer_ms"]:
            inf[r["node"]].append(float(r["infer_ms"]))
    d = dict(fps_per_src=fps, offered_fps=round(
        cap / dur, 1), policy=pol, seed=seed, captured=cap, received=len(rows), sent=dec["send"],
             rejected=sum((v for k, v in dec.items()
                           if k != "send")), processed=len(done), throughput_fps=round(
                               len(done) / dur, 1), ontime=ont, goodput_fps=round(
                                   ont / dur, 1), ontime_pct_of_captured=round(
                                       100 * ont / cap, 2),
             ontime_pct_of_processed=round(100 * ont / len(done), 2) if done else 0,
             lat_p50=round(st.median(lat), 1), lat_p95=round(
                 sorted(lat)[int(0.95 * len(lat)) - 1], 1), lat_p99=round(
                     sorted(lat)[int(0.99 * len(lat)) - 1], 1))
    for n in nodes:
        d["share_" + n] = round(cnt[n] / max(1, len(done)), 3)
        d["infer_med_" + n] = round(st.median(inf[n]), 2) if inf[n] else ""
    out.append(d)
w = csv.DictWriter(open("sat_per_run.csv", "w", newline=""), fieldnames=list(out[0].keys()))
w.writeheader()
w.writerows(out)
agg = collections.defaultdict(list)
for d in out:
    agg[d["fps_per_src"], d["policy"]].append(d)
print("fps/src offered pol | thr goodput ontime%cap ontime%proc rej p50 p99 | infer nx1..nano1")
for k in sorted(agg):
    v = agg[k]
    m = lambda key: round(st.mean((x[key] for x in v)), 1)
    sd = lambda key: round(st.stdev((x[key] for x in v)), 1)
    print(k[0], m("offered_fps"), k[1], "|", m("throughput_fps"),
          f"{m('goodput_fps')}±{sd('goodput_fps')}", m("ontime_pct_of_captured"),
          m("ontime_pct_of_processed"), m("rejected"), m("lat_p50"), m("lat_p99"), "|", [
              round(st.mean((float(x["infer_med_" + n])
                             for x in v if x["infer_med_" + n] != "")), 1) for n in nodes
          ], [round(st.mean((x["share_" + n] for x in v)), 2) for n in nodes])
