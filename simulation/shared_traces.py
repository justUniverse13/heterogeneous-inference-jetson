import argparse
import csv
import gzip
import random
import statistics as st
from pathlib import Path

NODES = ["nx1", "nx2", "nx3", "nx4", "nano1"]
DATA = Path(__file__).resolve().parent.parent / "data/main/service_times_119fps.csv.gz"
MODES = [("equal links, 4 ms", {}, 159), ("equal links, 4 ms", {}, 178),
         ("link to nx4 59 ms", {"nx4": 59.0}, 136)]
SWEEP = [5, 15, 25, 30, 33, 34, 36, 45, 59]
RULES = ["round_robin", "proportional", "count_times_estimate", "residual_sum", "residual_max"]

def load():
    times = {n: [] for n in NODES}
    with gzip.open(DATA, "rt") as f:
        for r in csv.DictReader(f):
            times[r["node"]].append(float(r["infer_ms"]))
    return times

def simulate(times, rule, fps, seed, link, deadline=100.0, duration=120.0):
    mean = {n: st.mean(v) for n, v in times.items()}
    rate = {n: 1000 / v for n, v in mean.items()}
    total = sum(rate.values())
    rng = random.Random(seed)
    period = 4000 / fps
    start = [rng.uniform(0, period) for _ in range(4)]
    arrivals = []
    for k in range(4):
        t = start[k]
        while t < duration * 1000:
            arrivals.append(t)
            t += period
    arrivals.sort()
    trace = {n: [rng.choice(times[n]) for _ in range(len(arrivals))] for n in NODES}
    free = dict.fromkeys(NODES, 0.0)
    link_free = dict.fromkeys(NODES, 0.0)
    queue = {n: [] for n in NODES}
    estimate = dict(mean)
    credit = dict.fromkeys(NODES, 0.0)
    latency = []
    differs = dict.fromkeys(RULES[2:], 0)
    turn = 0
    for j, t in enumerate(arrivals):
        residual = {}
        for n in NODES:
            while queue[n] and queue[n][0][0] <= t:
                _, s = queue[n].pop(0)
                estimate[n] = 0.9 * estimate[n] + 0.1 * s
            if queue[n]:
                done = max(0.0, t - (queue[n][0][0] - queue[n][0][1]))
                residual[n] = max(0.0, estimate[n] - done) + (len(queue[n]) - 1) * estimate[n]
            else:
                residual[n] = 0.0
        cost = {
            "count_times_estimate": {n: link[n] + (len(queue[n]) + 1) * estimate[n]
                                     for n in NODES},
            "residual_sum": {n: link[n] + residual[n] + estimate[n] for n in NODES},
            "residual_max": {n: max(link[n], residual[n]) + estimate[n] for n in NODES}
        }
        reference = min(NODES, key=cost["residual_sum"].get)
        if rule == "round_robin":
            node = NODES[turn % len(NODES)]
            turn += 1
        elif rule == "proportional":
            for n in NODES:
                credit[n] += rate[n] / total
            node = max(NODES, key=credit.get)
            credit[node] -= 1
        else:
            node = min(NODES, key=cost[rule].get)
        for k in differs:
            differs[k] += min(NODES, key=cost[k].get) != reference
        s = trace[node][j]
        link_free[node] = max(t, link_free[node]) + link[node]
        end = max(link_free[node], free[node]) + s
        free[node] = end
        queue[node].append((end, s))
        latency.append(end - t)
    latency.sort()
    n = len(latency)
    return (100 * sum(x <= deadline for x in latency) / n, latency[n // 2],
            latency[int(0.95 * n)], {k: 100 * v / n for k, v in differs.items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sweep", action="store_true",
                    help="change only the transfer time to nx4 at 136 fps")
    a = ap.parse_args()
    times = load()
    if a.sweep:
        rate = {n: 1000 / st.mean(v) for n, v in times.items()}
        flow = 136 * rate["nx4"] / sum(rate.values())
        print(f"proportional flow to nx4 {flow:.2f} fps, critical transfer {1000 / flow:.2f} ms")
        print("transfer to nx4, ms | rule | on time, % | p95, ms")
        for u in SWEEP:
            link = {n: float(u) if n == "nx4" else 4.0 for n in NODES}
            for rule in ("proportional", "residual_sum"):
                r = [simulate(times, rule, 136, s, link) for s in range(1, a.seeds + 1)]
                print(u, "|", rule, "|", f"{st.mean(x[0] for x in r):.2f} |",
                      f"{st.mean(x[2] for x in r):.1f}")
        raise SystemExit
    print("samples", sum(map(len, times.values())))
    print("mode | fps | rule | on time, % | p50, ms | p95, ms | decisions unlike residual_sum, %")
    for title, special, fps in MODES:
        link = {n: special.get(n, 4.0) for n in NODES}
        res = {k: [simulate(times, k, fps, s, link) for s in range(1, a.seeds + 1)] for k in RULES}
        for rule, r in res.items():
            unlike = [x[3].get(rule) for x in res["residual_sum"]]
            print(title, "|", fps, "|", rule, "|",
                  " | ".join(f"{st.mean(x[i] for x in r):.1f}" for i in range(3)), "|",
                  "" if unlike[0] is None else f"{st.mean(unlike):.0f}")
