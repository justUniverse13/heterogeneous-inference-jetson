import csv, os, subprocess, sys, time

pid, out = sys.argv[1:3]
dev = (os.environ.get("MONITOR_DEV") or subprocess.run(
    "ip route get $(getent ahostsv4 nx2 | awk '{print $1; exit}') | grep -o 'dev [^ ]*' | cut"
    " -d' ' -f2", shell=True, capture_output=True, text=True).stdout.strip())
hz = os.sysconf("SC_CLK_TCK")

def one():
    p = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    c = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    r = t = 0
    for l in open("/proc/net/dev"):
        if l.strip().startswith(dev + ":"):
            q = l.split(":", 1)[1].split()
            r, t = (int(q[0]), int(q[8]))
    return (time.time(), (int(p[11]) + int(p[12])) / hz, sum(c) / hz, (c[3] + c[4]) / hz, r, t)

w = csv.writer(open(out, "w", newline=""))
w.writerow(["t", "coord_cpu_pct", "nx1_cpu_pct", "rx_mbps", "tx_mbps"])
a = one()
while True:
    time.sleep(1)
    try:
        b = one()
    except OSError:
        break
    d = b[0] - a[0]
    w.writerow([
        round(b[0] * 1000),
        round(100 * (b[1] - a[1]) / d, 1),
        round(100 * (1 - (b[3] - a[3]) / max(b[2] - a[2], 1e-09)), 1),
        round((b[4] - a[4]) * 8e-06 / d, 1),
        round((b[5] - a[5]) * 8e-06 / d, 1)
    ])
    a = b
