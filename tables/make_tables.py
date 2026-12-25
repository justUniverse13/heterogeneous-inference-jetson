import argparse
import csv
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

def read(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def group(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out

def col(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in (None, "")]

def avg(rows, key, digits=1):
    return f"{st.fmean(col(rows, key)):.{digits}f}"

def spread(rows, key, digits=1):
    v = col(rows, key)
    return f"{st.fmean(v):.{digits}f} ± {st.stdev(v):.{digits}f}"

def paired(a, b, key="ontime_all"):
    x = {r["seed"]: float(r[key]) for r in a}
    y = {r["seed"]: float(r[key]) for r in b}
    d = [x[s] - y[s] for s in sorted(set(x) & set(y))]
    m = st.fmean(d)
    h = T975[len(d) - 1] * st.stdev(d) / math.sqrt(len(d))
    return f"{m:.1f} ({m - h:.1f}; {m + h:.1f})"

def show(number, title, header, rows):
    print(f"\n## Table {number}. {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")

def t2_11():
    a, b = (group(read(f"main/load_{q}.csv"), "rule") for q in (136, 168))
    rows = []
    for k in sorted(a):
        x, y = a[k], b[k]
        rej = 100 * sum(col(y, "rejected")) / sum(col(y, "captured"))
        rows.append((k[0], spread(x, "ontime_adm", 2), spread(y, "ontime_adm"), f"{rej:.1f}",
                     avg(y, "lat_p95"), spread(y, "goodput", 0)))
    show("2.11", "Offered 136 and 168 fps, background load",
         ["rule", "136: on time of admitted, %", "168: on time of admitted, %",
          "168: rejected, %", "168: p95, ms", "168: goodput, fps"], rows)

def t2_12():
    g = group(read("e04_fixed_limits/per_run.csv"), "rule")
    show("2.12", "Fixed queue limits and admission, 168 fps, deadline 100 ms",
         ["rule", "on time of offered, %", "on time of admitted, %", "goodput, fps", "p95, ms"],
         [(k[0], spread(v, "ontime_all"), spread(v, "ontime_adm"), spread(v, "goodput"),
           avg(v, "lat_p95")) for k, v in sorted(g.items())])

def t2_16():
    names = [("60 ms", "deadline_60"), ("80 ms", "deadline_80"), ("150 ms", "deadline_150"),
             ("nodes slowed down, 2 to 60 s after the event", "slow_nodes_window")]
    rows = []
    for title, f in names:
        g = {k[0]: v for k, v in group(read(f"e07_deadlines/{f}.csv"), "rule").items()}
        p = g["proposed_fin_none_wall"]
        c = g["earliest_finish_cap32_none_wall"]
        m = g.get("earliest_finish_capD_none_wall")
        rows.append((title, spread(c, "ontime_all"), spread(m, "ontime_all") if m else "",
                     spread(p, "ontime_all"), paired(p, c), paired(p, m) if m else ""))
    show("2.16", "On time of offered frames under changed conditions, %",
         ["condition", "fixed 3/2", "limits for this deadline", "admission",
          "admission minus fixed", "admission minus limits"], rows)

def t3_11():
    g = group(read("e09_full_chain/per_run.csv"), "x", "rule")
    show("3.11", "Full chain with tiles",
         ["share of the bound", "rule", "offered, fps", "on time, %", "goodput, fps",
          "processed, fps"],
         [(k[0], k[1], avg(v, "offered_fps"), spread(v, "ontime_all"), avg(v, "goodput"),
           avg(v, "processed_fps")) for k, v in sorted(g.items())])

def t3_12():
    g = group(read("e16_tiles_vs_whole/per_run.csv"), "deadline_ms", "load_index", "method")
    show("3.12", "Tiles and whole frames at native resolution",
         ["deadline, ms", "load", "method", "offered, fps", "on time, %", "p50, ms"],
         [(*k, avg(v, "offered_fps"), spread(v, "ontime_all"), avg(v, "p50", 0))
          for k, v in sorted(g.items(), key=lambda q: (float(q[0][0]), q[0][1:]))])

def t3_14():
    g = group(read("e18_fixed_send_moments/per_run.csv"), "method")
    show("3.14", "Deadline 60 ms, identical send moments",
         ["method", "on time, %", "p50 / p95, ms", "rejected, %"],
         [(k[0], spread(v, "ontime_all"), avg(v, "p50", 0) + " / " + avg(v, "p95", 0),
           avg(v, "rejected_pct")) for k, v in sorted(g.items())])

def t4_9():
    rows = read("main/saturation.csv")
    for r in rows:
        r["load"] = f"{round(float(r['offered_fps']) / 19.83) * 20}"
    g = group(rows, "load", "rule")
    show("4.9", "Saturation without background load",
         ["nominal load", "rule", "offered, fps", "goodput, fps", "processed, fps", "on time, %"],
         [(*k, avg(v, "offered_fps"), spread(v, "goodput"), avg(v, "throughput"),
           avg(v, "ontime_all", 2)) for k, v in sorted(g.items(), key=lambda q:
                                                       (int(q[0][0]), q[0][1]))])

def t4_10():
    rows = read("e12_saturation_and_sets/node_sets.csv")
    for r in rows:
        r["set"] = r["rule"].split("_w")[1]
        r["short"] = r["rule"].split("_cap")[0]
    g = group(rows, "set", "short")
    show("4.10", "Four node sets", ["nodes", "rule", "offered, fps", "on time, %",
                                    "processed, fps"],
         [(*k, avg(v, "offered_fps"), avg(v, "ontime_all"), avg(v, "throughput"))
          for k, v in sorted(g.items(), key=lambda q: (len(q[0][0]), q[0]))])

def t4_11():
    out = []
    for mbps in (100, 50):
        g = group(read(f"e10_slow_link/link_{mbps}.csv"), "rule")
        for k, v in sorted(g.items()):
            out.append((mbps, k[0], f"{100 * st.fmean(col(v, 'share_nx4')):.1f}",
                        spread(v, "ontime_all"), avg(v, "lat_p50", 0) + " / " + avg(v, "lat_p95", 0)))
    show("4.11", "Slow link to nx4, 136 fps",
         ["link, Mbit/s", "rule", "share of nx4, %", "on time, %", "p50 / p95, ms"], out)

def t4_12():
    g = group(read("e13_decoding_threads/single_node.csv"), "node", "decoding_threads")
    show("4.12", "Rate of one node", ["node", "decoding threads", "processed, fps"],
         [(*k, avg(v, "processed_fps")) for k, v in sorted(g.items())])

def t4_13():
    g = group(read("e13_decoding_threads/cluster.csv"), "requested_fps", "rule")
    show("4.13", "Cluster with several decoding threads",
         ["requested, fps", "rule", "offered, fps", "on time, %", "goodput, fps", "p50 / p95, ms"],
         [(*k, spread(v, "offered_fps"), spread(v, "ontime_all"), avg(v, "goodput"),
           avg(v, "p50", 0) + " / " + avg(v, "p95", 0)) for k, v in sorted(g.items())])

def t5_6():
    rows = read("e11_model_split/per_run.csv")
    pred = {round(float(r["gpu_hz"]) / 1e6): r
            for r in read("e11_model_split/forecast.csv") if r["k"] == "4"}
    out = []
    for f in (918, 714, 510, 408, 306):
        pick = lambda name: [float(r["fps"]) for r in rows
                             if r["config"] == name and r["gpu_mhz"] not in ("", None)
                             and round(float(r["gpu_mhz"])) == f and r["fps"]]
        one, two = st.fmean(pick("full_nx1")), st.fmean(pick("k4_rx"))
        p = pred[f]
        out.append((f, f"{float(p['T_ref']):.2f}", f"{float(p['cycle_ms']):.2f} / {1000 / two:.2f}",
                    f"{two:.1f}", f"{one:.1f}", f"{float(p['T_ref']) / float(p['cycle_ms']):.2f} / {two / one:.2f}",
                    p["criterion"]))
    show("5.6", "Split after layer 4 at five GPU frequencies",
         ["GPU, MHz", "T_ref, ms", "cycle predicted / measured, ms", "split, fps", "one node, fps",
          "ratio predicted / measured", "criterion allows"], out)

TABLES = {k[1:].replace("_", "."): v for k, v in list(globals().items())
          if re.fullmatch(r"t\d_\d+", k)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="*", help="table numbers, all by default")
    a = ap.parse_args()
    for q in a.tables or TABLES:
        TABLES[q]()
