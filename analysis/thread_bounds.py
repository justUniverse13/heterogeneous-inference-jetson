import csv, json, os, statistics as st, sys, time

R = "runs_e13"

def fps(d):
    t = sorted((float(r["t_result"]) for r in csv.DictReader(open(d + "/frames_coord.csv"))
                if r["t_result"]))
    a, b = (t[0] + 0.15 * (t[-1] - t[0]), t[-1] - 0.15 * (t[-1] - t[0]))
    return sum((a <= x < b for x in t)) / (b - a) * 1000

def avg(d, k):
    v = [float(r[k]) for r in csv.DictReader(open(d + "/frames_coord.csv")) if r.get(k)]
    return st.fmean(v) if v else float("nan")

if sys.argv[1] == "choose":
    F = {n: {N: fps(f"{R}/single_{n}_N{N}") for N in range(5)} for n in ("nx1", "nx4", "nano1")}
    F["nx"] = {N: (F["nx1"][N] + F["nx4"][N]) / 2 for N in range(5)}
    for n in ("nx1", "nx4", "nano1"):
        print(
            n, " | ".join(
                (f"N={N}: {F[n][N]:.1f} fps, cycle"
                 f" {avg(f'{R}/single_{n}_N{N}', 'cycle_ms' if N else 'infer_ms'):.1f} ms"
                 for N in range(5))))
    pick = lambda f: next((N for N in range(1, 4) if f[N + 1] / f[N] < 1.05), 4)
    o = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), nx=pick(F["nx"]), nano=pick(F["nano1"]),
             fps=F)
    json.dump(o, open(R + "/threads.json", "w"), indent=1)
    print("selected: Orin NX N =", o["nx"], ", Orin Nano N =", o["nano"])
else:
    v = json.load(open(R + "/threads.json"))
    mu = {
        "nx1": v["fps"]["nx1"][str(v["nx"])], "nx4": v["fps"]["nx4"][str(v["nx"])],
        "nano1": v["fps"]["nano1"][str(v["nano"])]
    }
    for n in ("nx2", "nx3"):
        mu[n] = fps(f"{R}/single_{n}_N{v['nx']}")
    S, m = (sum(mu.values()), 5 * min(mu.values()))
    json.dump(
        dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), threads_nx=v["nx"], threads_nano=v["nano"],
             mu=mu, sum_mu=S, M_min_mu=m, eta=1 - m / S, port_fps_estimate=316),
        open(R + "/bounds.json", "w"), indent=1)
