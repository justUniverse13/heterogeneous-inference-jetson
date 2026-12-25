import json, sys

d = json.load(open("split_points.json"))
T = 7.94
L = 0.3
B = 900.0
rows = d["rows"]
sz = d["sizes_bytes"]
KiB = 1024

def bud(a, B):
    return max(0.0, B * 1000000.0 / 8 * (a * T - L) * 0.001)

def req(a, db):
    t = a * T - L
    return None if t <= 0 else db * 8 / (t * 0.001) / 1000000.0

out = []
for r in rows:
    k = r["cut_after"]
    a = r["alpha"]
    db = r["d_bytes"]
    nv = sz[str(k)]
    Tpre = a * T
    Tsuf = (1 - a) * T
    thop = L + db * 8 / (B * 1000000.0) * 1000.0
    out.append(
        dict(k=k, layer=r["layer"], alpha=a, C=r["crossing"], d_kib=db / KiB,
             naive_kib=nv / KiB, Tpre=Tpre, Tsuf=Tsuf, budget_kib=bud(a, B) / KiB, feas=db < bud(
                 a, B), naive_feas=nv < bud(a, B), req=req(a, db), req_naive=req(a, nv),
             thop=thop, fps=1000 / max(Tpre, thop + Tsuf), lat=Tpre + thop + Tsuf))
s = {}
s["T_ref"] = T
s["L"] = L
s["B"] = B
s["dmax_kib"] = B * 1000000.0 / 8 * (T - L) * 0.001 / KiB
s["n_feas_900"] = sum((o["feas"] for o in out))
s["min_d_kib"] = min((o["d_kib"] for o in out))
s["min_d_k"] = [o["k"] for o in out if o["d_kib"] == s["min_d_kib"]]
s["max_budget_kib"] = max((o["budget_kib"] for o in out))
s["Tref_limit_ms"] = s["min_d_kib"] * KiB * 8 / (B * 1000000.0) * 1000.0 + L
s["Tref_limit_3060_dmax"] = B * 1000000.0 / 8 * (d["t_full_measured_ms"] - L) * 0.001 / KiB
f = [o for o in out if o["req"]]
m = min(f, key=lambda o: o["req"])
s["thr_mbps"] = m["req"]
s["thr_k"] = m["k"]
fn = [o for o in out if o["req_naive"]]
mn = min(fn, key=lambda o: o["req_naive"])
s["thr_naive_mbps"] = mn["req_naive"]
s["thr_naive_k"] = mn["k"]
s["thr_ratio"] = s["thr_mbps"] / s["thr_naive_mbps"]
s["naive_false_pos"] = [o["k"] for o in out if o["naive_feas"] and (not o["feas"])]
s["max_ratio"] = max((o["d_kib"] / o["naive_kib"] for o in out))
s["max_ratio_k"] = [o["k"] for o in out if o["d_kib"] / o["naive_kib"] == s["max_ratio"]]
for BB in [1000, 2500, 5000, 10000, 25000]:
    s[f"n_feas_{BB}"] = sum((o["d_kib"] * KiB < bud(o["alpha"], BB) for o in out))
best = max(out, key=lambda o: o["fps"])
s["best_k"] = best["k"]
s["best_fps"] = best["fps"]
s["best_lat"] = best["lat"]
s["central_fps"] = 1000 / T
s["Tpre_lt_Tref_all"] = all((o["Tpre"] < T for o in out))
s["budget_zero"] = [o["k"] for o in out if o["budget_kib"] == 0]
s["t_full_3060"] = d["t_full_measured_ms"]
s["sum_layers_3060"] = d["total_layer_ms"]
s["ratio_min_d_to_dmax"] = s["min_d_kib"] / s["dmax_kib"]
json.dump(dict(summary=s, rows=out), open("derived.json", "w"), ensure_ascii=False, indent=1)
for k, v in s.items():
    print(k, v)
print()
for o in out:
    print(o["k"], o["layer"], "%.3f" % o["alpha"], o["C"], "%.0f" % o["d_kib"],
          "%.0f" % o["naive_kib"], "%.0f" % o["budget_kib"], o["feas"], o["naive_feas"],
          "%s" % (None if o["req"] is None else round(o["req"])),
          "%s" % (None if o["req_naive"] is None else round(o["req_naive"])))
