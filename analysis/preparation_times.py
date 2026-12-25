import csv, glob, json, statistics as st, sys, time

R, R16 = ("runs_live", "runs_whole")
SRC = ["nx2", "nx3", "nx4", "nano1"]
t = {n: json.load(open(f"{R}/time/{n}.json")) for n in SRC}
B = [k for k in ("b1", "b2", "b4", "b8") if all((k in t[n] for n in SRC))]

def choose(nodes):
    s = {k: sum((t[n][k]["median"] for n in nodes)) for k in B}
    return next((k for k in B if s[k] <= 1.05 * min(s.values())))

sp = dict(NX=choose(["nx2", "nx3", "nx4"]), NANO=choose(["nano1"]))
p = {
    "live_tiles": {n: t[n][sp["NANO" if n == "nano1" else "NX"]]["median"]
                   for n in SRC}, "reencoded_tiles": {n: t[n]["r1"]["median"] for n in SRC},
    "ready_tiles": {n: 0.0 for n in SRC}
}

def in_time(load, D, extra):
    o = []
    for d in sorted(glob.glob(f"{R16}/tiles_x{load}_D{D}_s?")):
        n = sum((1 for f in glob.glob(d + "/frames_src*.csv") for _ in csv.DictReader(open(f))))
        o.append(100 * sum(
            (1 for q in csv.DictReader(open(d + "/frames_coord.csv"))
             if q["lat_e2e_ms"] and float(q["lat_e2e_ms"]) + extra[q["src"]] <= D)) / n)
    if not o:
        sys.exit(f"no logs in {R16}/tiles_x{load}_D{D}_s?")
    return dict(mean=round(st.fmean(o), 1), seeds=[round(x, 1) for x in o])

r = dict(
    time=time.strftime("%Y-%m-%dT%H:%M:%S"), method=sp, preparation_ms=p, in_time_estimate={
        k: {f"D{D}_x{x}": in_time(x, D, v) for x, D in ((0, 60), (0, 80), (2, 100))}
        for k, v in p.items()
    })
SZ = dict(nx2="1088x1920", nx3="1088x1920", nx4="896x1184", nano1="1088x1664")
for k in ("1", "4"):
    m = {}
    for f in glob.glob(f"{R}/time_whole/*_{k}.json"):
        q = json.load(open(f))
        m.setdefault(q["node"], {})[q["input_size"]] = q["total"]["mean"]
    if len(m) < 5 or any((len(v) < 3 for v in m.values())):
        sys.exit(f"no whole-frame times, threads {k}")
    c = {n: st.fmean((v[z] for z in SZ.values())) for n, v in sorted(m.items())}
    r["whole_" + k] = dict(
        frame_ms=m, bound_fps=round(sum((1000 / x for x in c.values())), 1), s0_ms=round(
            st.fmean(c.values()), 1), s0_sizes=",".join(
                (f"{z}={st.fmean((v[z] for v in m.values())):.1f}"
                 for z in dict.fromkeys(SZ.values()))), full_hd_fastest_ms=round(
                     min((v["1088x1920"] for v in m.values())), 1))
fhd = max(p["live_tiles"]["nx2"], p["live_tiles"]["nx3"])
r["full_hd_ms"] = fhd
r["series_required"] = fhd <= 25.0
json.dump(r, open(f"{R}/preparation_times.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(r, indent=1, ensure_ascii=False))
