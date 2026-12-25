import csv, glob, os, re, statistics as st, json

D = 100.0
rows = []
for run in sorted(glob.glob("x/runs_cfail/cfail_*")):
    name = os.path.basename(run)
    sb = int(re.search("sb(\\d)", name).group(1))
    seed = int(name[-1])
    tk = float(re.search("t_ms=(\\d+)", open(run + "/kill.log").read()).group(1))
    sent = {}
    for f in glob.glob(run + "/frames_src*.csv"):
        src = f.split("frames_src")[1][:-4]
        for r in csv.DictReader(open(f)):
            if r["sent"] == "1":
                sent[src, int(r["frame"])] = (float(r["t_capture"]), r["coord"])
    res = {}
    for c in ["c1", "c2"]:
        p = run + f"/{c}/frames_coord.csv"
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            if r["decision"] == "send" and r["t_result"]:
                res[r["src"], int(r["frame"])] = (float(r["lat_e2e_ms"]), c, float(r["t_result"]))
    fo = []
    for f in glob.glob(run + "/src_*.log"):
        for l in open(f):
            m = re.search("failover\\S*.*?t=(\\d+\\.?\\d*)", l)
    c2log = run + "/coord2.log"
    srct = []
    agt = []
    if os.path.exists(c2log):
        for l in open(c2log):
            m = re.match("source (\\S+) t=([\\d.]+)", l)
            if m:
                srct.append(float(m.group(2)) - tk)
            m = re.match("agent (\\S+) t=([\\d.]+)", l)
            if m:
                agt.append(float(m.group(2)) - tk)
    tfirst = min([v[2] for v in res.values() if v[1] == "c2"], default=None)
    t0 = min((v[0] for v in sent.values()))
    tend = max((v[0] for v in sent.values()))

    def win(a, b):
        ks = [k for k, v in sent.items() if a <= v[0] < b]
        n = len(ks)
        proc = [k for k in ks if k in res]
        ont = [k for k in proc if res[k][0] <= D]
        dur = (b - a) / 1000
        return (n, len(proc), len(ont), len(ont) / dur)

    pre = win(t0 + 10000, tk)
    post = win(tk, tend + 1)
    post2 = win(tk + 2000, tend + 1)
    gap = win(tk, tk + 2000)
    lat2 = [res[k][0] for k, v in sent.items() if v[0] >= tk + 2000 and k in res]
    rows.append(
        dict(run=name, standby=sb, seed=seed, src_failover_s=round(st.mean(srct) /
                                                                   1000, 3) if srct else "",
             src_failover_max_s=round(max(srct) / 1000, 3) if srct else "",
             agent_failover_s=round(st.mean(agt) / 1000, 3) if agt else "",
             first_result_c2_s=round((tfirst - tk) / 1000, 3) if tfirst else "",
             sent_total=len(sent), proc_total=len(res), pre_sent=pre[0], pre_ontime_pct=round(
                 100 * pre[2] / pre[0], 2), pre_goodput=round(
                     pre[3], 1), post_sent=post[0], post_proc=post[1],
             post_ontime_pct=round(100 * post[2] / post[0], 2) if post[0] else 0,
             lost_first2s=gap[0] - gap[1], post2_sent=post2[0], post2_proc_pct=round(
                 100 * post2[1] / post2[0], 2) if post2[0] else 0, post2_ontime_pct=round(
                     100 * post2[2] / post2[0], 2) if post2[0] else 0, post2_goodput=round(
                         post2[3], 1), post2_lat_p50=round(st.median(lat2), 1) if lat2 else "",
             post2_lat_p99=round(sorted(lat2)[int(0.99 * len(lat2)) - 1], 1) if lat2 else ""))
w = csv.DictWriter(open("cfail_per_run.csv", "w", newline=""), fieldnames=list(rows[0].keys()))
w.writeheader()
w.writerows(rows)
for r in rows:
    print(r)
