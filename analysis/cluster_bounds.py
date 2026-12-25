import argparse
import json

def bounds(rates, subtasks=1.0):
    total = sum(rates.values())
    uniform = len(rates) * min(rates.values())
    return dict(nodes=len(rates), subtasks=subtasks, uniform_fps=uniform / subtasks,
                sum_fps=total / subtasks, eta=1.0 - uniform / total)

def mean_subtasks(sources):
    return sum(f * k for f, k in sources) / sum(f for f, _ in sources)

def eta_grows(rates, new_rate):
    m, low, total = (len(rates), min(rates.values()), sum(rates.values()))
    before = 1.0 - m * low / total
    after = 1.0 - (m + 1) * min(low, new_rate) / (total + new_rate)
    return after > before

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rates", help="JSON file: node name -> frames or tiles per second")
    ap.add_argument("--key", default="")
    ap.add_argument("--sources", default="", help="fps:tiles,fps:tiles,...")
    a = ap.parse_args()
    rates = json.load(open(a.rates))
    for k in filter(None, a.key.split(".")):
        rates = rates[k]
    q = [tuple(map(float, x.split(":"))) for x in a.sources.split(",") if x]
    print(json.dumps(bounds(rates, mean_subtasks(q) if q else 1.0), indent=1))
