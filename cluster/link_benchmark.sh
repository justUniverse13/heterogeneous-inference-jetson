#!/usr/bin/env bash
mkdir -p ~/item1/bench && cd ~/item1/bench
for pair in "nx1 nx2" "nx1 nano1" "nx3 nx4"; do
  set -- $pair; a=$1; b=$2
  ssh "$b" "pkill iperf3; iperf3 -s -D"; sleep 1
  ssh "$a" "iperf3 -c $b -t 30 -J" > "iperf_${a}_${b}.json"
  ssh "$a" "ping -c 200 -i 0.05 -q $b" > "ping_${a}_${b}.txt"
  ssh "$b" "pkill iperf3"
done
python3 - <<'PY'
import json, glob, re
bws, rtts = [], []
for f in sorted(glob.glob("iperf_*.json")):
    bw = json.load(open(f))["end"]["sum_received"]["bits_per_second"] / 1e6
    bws.append(bw); print(f"{f[6:-5]}: {bw:.1f} Mbit/s")
for f in sorted(glob.glob("ping_*.txt")):
    t = open(f).read(); m = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", t)
    loss = re.search(r"([\d.]+)% packet loss", t).group(1)
    rtts.append(float(m.group(2)))
    print(f"{f[5:-4]}: RTT min/avg/max/mdev {m.group(1)}/{m.group(2)}/{m.group(3)}/{m.group(4)} ms, loss {loss}%")
open("link.env", "w").write(f"BW_MBPS={min(bws):.0f}\nLAT_MS={sum(rtts)/len(rtts)/2:.3f}\n")
print(open("link.env").read())
PY
