import argparse
import csv
import gzip
import statistics as st
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LOGS = DATA / "failover_logs"
DEADLINE = 100.0
WARM_UP = 10.0
END = 1e9

def number(x):
    return float(x) if x else None

def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("t_capture_ms", "t_result_ms", "lat_e2e_ms", "lat_coord_ms"):
            r[k] = number(r[k])
        r["passed"], r["sent"] = (r["passed"] == "1", r["sent"] == "1")
    return rows

def count(rows, start, end):
    w = [r for r in rows if start * 1000 <= r["t_capture_ms"] < end * 1000]
    sent = [r for r in w if r["sent"]]
    admitted = [r for r in sent if r["decision"] == "send"]
    done = [r for r in admitted if r["t_result_ms"] is not None]
    source = sum(r["lat_e2e_ms"] <= DEADLINE for r in done)
    coordinator = sum(r["lat_coord_ms"] <= DEADLINE for r in done)
    return dict(captured=len(w), passed=sum(r["passed"] for r in w), sent=len(sent),
                no_record=sum(not r["coordinator"] for r in sent),
                rejected=sum(r["decision"] == "reject" for r in sent), admitted=len(admitted),
                completed=len(done), ontime_source_clock=source,
                ontime_coordinator_clock=coordinator)

def share(a, b):
    return round(100 * a / b, 3) if b else ""

def windows(rows):
    first = min(r["t_capture_ms"] for r in rows) / 1000
    last = max(r["t_capture_ms"] for r in rows) / 1000
    return [("before", first + WARM_UP, 0.0), ("after_all", 0.0, last + 0.001),
            ("after_0_2s", 0.0, 2.0), ("after_from_2s", 2.0, last + 0.001),
            ("after_0_5s", 0.0, 5.0), ("after_5_35s", 5.0, 35.0),
            ("after_from_5s", 5.0, last + 0.001)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "failover_counters.csv"))
    a = ap.parse_args()
    out = []
    for path in sorted(LOGS.glob("*.csv.gz")):
        experiment, run = path.name[:-7].split("__")
        rows = load(path)
        first = [r["t_result_ms"] for r in rows if r["coordinator"] == "c2" and r["t_result_ms"]]
        for name, start, end in windows(rows):
            c = count(rows, start, end)
            out.append(dict(experiment=experiment, run=run, window=name, start_s=round(start, 3),
                            end_s=round(end, 3), **c,
                            not_completed=c["sent"] - c["completed"],
                            p_sent_pct=share(c["ontime_source_clock"], c["sent"]),
                            p_passed_pct=share(c["ontime_source_clock"], c["passed"]),
                            g_admitted_pct=share(c["ontime_source_clock"], c["admitted"]),
                            p_sent_coordinator_clock_pct=share(c["ontime_coordinator_clock"],
                                                               c["sent"]),
                            first_result_s=round(min(first) / 1000, 3) if first else ""))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    keys = ("sent", "no_record", "rejected", "not_completed", "p_sent_pct", "p_passed_pct", "g_admitted_pct",
            "p_sent_coordinator_clock_pct")
    print("experiment | rule | window | runs | " + " | ".join(keys))
    group = {}
    for r in out:
        rule = r["run"].rsplit("_s", 1)[0]
        group.setdefault((r["experiment"], rule, r["window"]), []).append(r)
    for k, v in group.items():
        cells = []
        for q in keys:
            x = [float(r[q]) for r in v if r[q] != ""]
            cells.append(f"{st.fmean(x):.2f} ± {st.stdev(x):.2f}" if len(x) > 1 else "")
        print(" | ".join(k), "|", len(v), "|", " | ".join(cells))

if __name__ == "__main__":
    main()
