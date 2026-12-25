import glob, json, os, re, statistics as st, sys, time

R = "runs_e16"
F = R + "/bounds.json"
SZ = ["1088x1920", "1088x1920", "896x1184", "1088x1664"]
if sys.argv[1] == "before":
    s9 = json.load(open("runs_e09/bound.json"))["s_ms"]
    k = {z: eval(z.replace("x", "*")) / 640**2 for z in SZ}
    q = st.fmean((k[z] for z in SZ))
    json.dump(
        dict(before_measurement=dict(
            time=time.strftime("%Y-%m-%dT%H:%M:%S"), tiles_by_pixels=k, mean=q, tile_ms=s9,
            frame_ms={n: {z: v * k[z] for z in k}
                      for n, v in s9.items()}, whole_bound_fps=sum((1000 / v
                                                                    for v in s9.values())) / q,
        )), open(F, "w"), indent=1,
    )
else:
    o = json.load(open(F))
    s = {}
    for f in glob.glob(R + "/timing/*.json"):
        r = json.load(open(f))
        s.setdefault(r["node"], {})[r["input_size"]] = r["total"]["mean"]
    s = {n: v for n, v in sorted(s.items()) if len(v) == 3}
    m = {n: st.fmean((v[z] for z in SZ)) for n, v in s.items()}
    L = sum((1000 / x for x in m.values()))
    f = [6.2, 9.3, 11.16, round(0.9 * L / 4, 2)]
    o["after_timing"] = dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%S"), nodes=list(m), frame_ms=s, mean_ms=m,
        mu={n: 1000 / x for n, x in m.items()}, whole_bound_fps=L, source_fps=f, s0_ms=round(
            st.fmean(m.values()), 1), s0_sizes=",".join(
                (f"{z}={st.fmean((v[z] for v in s.values())):.1f}" for z in dict.fromkeys(SZ))),
    )
    json.dump(o, open(F, "w"), indent=1)
