import argparse
import csv
import json
import os
import queue
import random
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np

HDR = struct.Struct("!II")

def send_msg(sock, lock, header, payload=b""):
    h = json.dumps(header).encode()
    with lock:
        sock.sendall(HDR.pack(len(h), len(payload)) + h + payload)

def recv_exact(sock, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:])
        if not k:
            raise ConnectionError("closed")
        got += k
    return buf

def recv_msg(sock):
    hl, pl = HDR.unpack(recv_exact(sock, HDR.size))
    header = json.loads(recv_exact(sock, hl))
    payload = recv_exact(sock, pl) if pl else b""
    return (header, payload)

def now_ms():
    return time.time() * 1000.0

class CsvLog:
    def __init__(self, path, fields, flush=True):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        self.w.writeheader()
        self.lock = threading.Lock()
        self.flush = flush

    def row(self, d):
        with self.lock:
            self.w.writerow(d)
            if self.flush:
                self.f.flush()

    def close(self):
        with self.lock:
            self.f.flush()

TILE, OVERLAP, JPEG_Q = (640, 64, 95)
CONF, IOU_IN, IOU_MERGE, CONTAIN = (0.25, 0.7, 0.55, 0.7)

def make_grid_tiles(w, h, tile=TILE, overlap=OVERLAP):
    step = tile - overlap
    tiles = []
    for y in range(0, max(1, h - overlap), step):
        for x in range(0, max(1, w - overlap), step):
            x0, y0, x1, y1 = (x, y, min(x + tile, w), min(y + tile, h))
            if x1 - x0 < tile and x1 == w:
                x0 = max(0, w - tile)
            if y1 - y0 < tile and y1 == h:
                y0 = max(0, h - tile)
            if (x0, y0, x1, y1) not in tiles:
                tiles.append((x0, y0, x1, y1))
    return tiles

def merge(boxes, scores, iou_thr=IOU_MERGE, contain=CONTAIN):
    n = len(boxes)
    if n == 0:
        return np.zeros(0, int)
    b = np.asarray(boxes, np.float32)
    sc = np.asarray(scores, np.float32)
    area = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    inter = np.maximum(
        0.0,
        np.minimum(b[:, None, 2], b[None, :, 2]) -
        np.maximum(b[:, None, 0], b[None, :, 0])) * np.maximum(
            0.0,
            np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]))
    union = area[:, None] + area[None, :] - inter
    over = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0) > iou_thr
    alive = np.ones(n, bool)
    keep = []
    for i in sc.argsort()[::-1]:
        if alive[i]:
            keep.append(int(i))
            alive &= ~over[i]
    k = np.array(sorted(keep))
    k = k[area[k] > 0]
    part = inter[np.ix_(k, k)] >= contain * area[k][:, None]
    return k[~(part & (sc[k][None, :] > sc[k][:, None])).any(1)]

def cut_encode(img):
    import cv2

    out = []
    for x0, y0, x1, y1 in make_grid_tiles(img.shape[1], img.shape[0]):
        ok, e = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        out.append((x0, y0, e.tobytes()))
    return out

def prep_one(q):
    import cv2

    cv2.setNumThreads(1)
    src, dst = q
    if dst.exists():
        return 0
    img = cv2.imread(str(src))
    parts = cut_encode(img)
    h = json.dumps(
        dict(w=img.shape[1], h=img.shape[0], tiles=[[x, y, len(e)]
                                                    for x, y, e in parts])).encode()
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(struct.pack("!I", len(h)) + h + b"".join((e for _, _, e in parts)))
    tmp.rename(dst)
    return len(parts)

def read_tls(path):
    d = path.read_bytes()
    n = struct.unpack("!I", d[:4])[0]
    return (json.loads(d[4:4 + n]), d[4 + n:])

def run_prep(a):
    from multiprocessing import Pool

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = sorted(Path(a.frames).glob("*.jpg"))
    if not fr:
        sys.exit(f"no *.jpg in {a.frames}")
    with Pool(a.jobs) as p:
        p.map(prep_one, [(f, out / (f.stem + ".tls")) for f in fr], chunksize=16)
    k = [read_tls(f)[0] for f in (out / (fr[0].stem + ".tls"), out / (fr[-1].stem + ".tls"))]
    size = sum((f.stat().st_size for f in out.glob("*.tls")))
    print(f"{a.frames}: frames {len(fr)}, tiles per frame {len(k[0]['tiles'])}, mean frame"
          f" {size / len(fr) / 1024:.0f} KiB, original"
          f" {sum((f.stat().st_size for f in fr)) / len(fr) / 1024:.0f} KiB")

def run_measure(a):
    import cv2

    fr = sorted(Path(a.frames).glob("*.jpg"))[:a.n]
    td, tc = ([], [])
    for f in fr:
        data = np.frombuffer(f.read_bytes(), np.uint8)
        t0 = time.perf_counter()
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        parts = cut_encode(img)
        td.append((t1 - t0) * 1000.0)
        tc.append((time.perf_counter() - t1) * 1000.0)
    tot = np.array(td) + np.array(tc)
    r = dict(frames=a.frames, n=len(fr), K=len(parts), decode_ms=float(np.mean(td)),
             cut_encode_ms=float(np.mean(tc)), total_ms=float(tot.mean()), total_p95=float(
                 np.percentile(tot, 95)))
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False))
    print(json.dumps(r, ensure_ascii=False))

class Tegra:
    def __init__(self, interval_ms=500):
        self.util = 0.0
        self.freq = None
        self.temp = None
        self.ok = False
        try:
            self.p = subprocess.Popen(
                ["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._loop, daemon=True).start()
            self.ok = True
        except FileNotFoundError:
            self.p = None

    def _loop(self):
        for line in self.p.stdout:
            m = re.search("GR3D_FREQ (\\d+)%(?:@\\[?(\\d+))?", line)
            if m:
                self.util = int(m.group(1)) / 100.0
                if m.group(2):
                    self.freq = int(m.group(2))
            t = re.search("[Gg][Pp][Uu]@([\\d.]+)C", line)
            if t:
                self.temp = float(t.group(1))

def clip_to_tile(d, w, h):
    if len(d) and (w, h) != (TILE, TILE):
        d = np.array(d, np.float32)
        x1, y1 = (np.minimum(d[:, 0] + d[:, 2], w), np.minimum(d[:, 1] + d[:, 3], h))
        d[:, 0], d[:, 1] = (np.minimum(d[:, 0], w), np.minimum(d[:, 1], h))
        d[:, 2], d[:, 3] = (x1 - d[:, 0], y1 - d[:, 1])
        d = d[(d[:, 2] > 0) & (d[:, 3] > 0)]
    return d

def run_agent(a):
    import cv2

    model = None
    if not a.mock:
        from trt_runner import TRTDetector

        model = TRTDetector(a.engine, conf=CONF, iou=IOU_IN, classes=(0, ))
        dummy = np.zeros((TILE, TILE, 3), np.uint8)
        for _ in range(20):
            model.detect(dummy)
    tegra = Tegra()
    hosts = a.coord_hosts.split(",") if a.coord_hosts else [a.coord_host]
    st = dict(sock=None, lock=threading.Lock(), epoch=0, idx=0, dead=set())
    q = queue.Queue()
    busy_ms = [0.0]
    busy_lock = threading.Lock()
    rng = random.Random(a.seed)

    def connect(start_idx):
        k = start_idx
        while True:
            host = hosts[k % len(hosts)]
            if host in st["dead"] and len(st["dead"]) < len(hosts):
                k += 1
                continue
            try:
                s_ = socket.create_connection((host, a.coord_port), timeout=1.0)
                s_.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s_.settimeout(a.hb_timeout if len(hosts) > 1 else None)
                lk = threading.Lock()
                send_msg(s_, lk, dict(type="hello", role="agent", node=a.node))
                st.update(sock=s_, lock=lk, idx=k % len(hosts))
                print(f"agent {a.node}: t={now_ms():.1f} connected to {host}:{a.coord_port}",
                      flush=True)
                return
            except OSError:
                k += 1
                time.sleep(0.1)

    def failover(reason):
        t = now_ms()
        try:
            st["sock"].close()
        except OSError:
            pass
        st["epoch"] += 1
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        st["dead"].add(hosts[st["idx"]])
        print(f"agent {a.node}: t={t:.1f} FAILOVER ({reason}) from {hosts[st['idx']]}",
              flush=True)
        connect(st["idx"] + 1)

    def reader():
        while True:
            sock = st["sock"]
            try:
                h, p = recv_msg(sock)
            except (socket.timeout, TimeoutError):
                failover("no heartbeat")
                continue
            except (ConnectionError, OSError):
                if len(hosts) > 1:
                    failover("connection closed")
                    continue
                os._exit(0)
            if h["type"] == "frame":
                h["t_agent_recv"] = now_ms()
                q.put((st["epoch"], h, p))
            elif h["type"] == "stop":
                os._exit(0)

    def send_cur(epoch, header, payload=b""):
        if epoch != st["epoch"]:
            return
        try:
            send_msg(st["sock"], st["lock"], header, payload)
        except OSError:
            pass

    def worker():
        while True:
            ep, h, p = q.get()
            if ep != st["epoch"]:
                continue
            t0 = now_ms()
            if model is None:
                time.sleep(max(0.0, rng.gauss(a.mock, a.mock * 0.05)) / 1000.0)
                g = np.random.default_rng([h["frame"], h["tile"]])
                n = int(g.integers(0, 25))
                det = np.concatenate([
                    g.uniform(0, 500, (n, 2)),
                    g.uniform(20, 140, (n, 2)),
                    g.uniform(0.25, 1, (n, 1)),
                    np.zeros((n, 1))
                ], 1)
            else:
                img = cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR)
                hh, ww = img.shape[:2]
                if (hh, ww) != (TILE, TILE):
                    img = cv2.copyMakeBorder(img, 0, TILE - hh, 0, TILE - ww, cv2.BORDER_CONSTANT,
                                             value=(114, 114, 114))
                det = clip_to_tile(model.detect(img), ww, hh)
            t1 = now_ms()
            with busy_lock:
                busy_ms[0] += t1 - t0
            send_cur(
                ep,
                dict(type="result", frame=h["frame"], src=h["src"], tile=h["tile"], node=a.node,
                     t_agent_recv=h["t_agent_recv"], t_start=t0, t_end=t1, infer_ms=t1 - t0,
                     ndet=len(det)),
                np.asarray(det, np.float32).tobytes())

    def reporter():
        last = now_ms()
        while True:
            time.sleep(a.report_s)
            t = now_ms()
            with busy_lock:
                own = busy_ms[0] / max(1.0, t - last)
                busy_ms[0] = 0.0
            last = t
            util = tegra.util if tegra.ok else min(1.0, own)
            send_cur(
                st["epoch"],
                dict(type="state", node=a.node, t=t, gpu_util=util, own_busy=own, bg=max(
                    0.0, util - own), qlen=q.qsize(), gpu_freq=tegra.freq, gpu_temp=tegra.temp))

    connect(0)
    for fn in (reader, worker, reporter):
        threading.Thread(target=fn, daemon=True).start()
    print(f"agent {a.node}: coordinators {hosts}, mock={a.mock}", flush=True)
    while True:
        time.sleep(1)

class NodeView:
    def __init__(self, node, sock, s0):
        self.node, self.sock, self.lock = (node, sock, threading.Lock())
        self.n = 0
        self.s_hat = s0
        self.util = 0.0
        self.bg = 0.0
        self.alive = True
        self.t_last = 0.0
        self.probe = False
        self.txq = None

    def start_tx(self):
        self.txq = queue.Queue()
        threading.Thread(target=self._tx, daemon=True).start()

    def _tx(self):
        while True:
            h, p = self.txq.get()
            try:
                send_msg(self.sock, self.lock, h, p)
            except OSError:
                self.alive = False
                return

def run_coordinator(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(
        json.dumps(vars(a), ensure_ascii=False, indent=1, default=sorted))
    flog = CsvLog(out / "frames_coord.csv", [
        "frame", "src", "bytes", "t_capture_src", "t_coord_recv", "decision", "node", "pred_ms",
        "t_result", "lat_coord_ms", "lat_e2e_ms", "infer_ms", "queue_ms", "t_agent_recv",
        "t_start", "t_end", "ndet", "probe", "file", "K", "spread_ms", "merge_ms"
    ])
    tlog = CsvLog(out / "tiles.csv", [
        "src", "frame", "tile", "node", "bytes", "t_send", "t_agent_recv", "t_start", "t_end",
        "s_ms", "t_back", "probe"
    ], flush=False)
    mlog = CsvLog(out / "merge.csv", ["src", "frame", "K", "n_before", "n_after", "merge_ms"],
                  flush=False)
    dlog = open(out / "dets.jsonl", "w", encoding="utf-8") if a.save_dets else None
    merge_ms = [a.merge0_ms]
    merge_q = queue.Queue()
    slog = CsvLog(out / "states.csv", [
        "t_coord", "node", "gpu_util", "own_busy", "bg", "qlen", "gpu_freq", "gpu_temp",
        "n_outstanding", "s_hat"
    ])
    nodes = {}
    pending = {}
    plock = threading.Lock()
    sources_done = set()
    nsrc_expected = a.sources
    D = a.deadline_ms
    B = a.bw_mbps * 1000000.0 / 8 / 1000.0
    caps = {k: int(x) for k, x in (q.split("=") for q in a.caps.split(","))} if a.caps else {}
    net = {}
    if a.net:
        for q in a.net.split(","):
            k, x = q.split("=")
            bw, lat = x.split(":")
            net[k] = (float(lat), float(bw) * 1000000.0 / 8 / 1000.0)
    unit = a.w_c == a.w_q == a.w_n == 1.0

    def predict(v, nbytes, extra=0):
        lat, bw = net.get(v.node, (a.lat_ms, B))
        return lat + nbytes / bw + (v.n + extra + 1) * v.s_hat

    def cost(v, nbytes, extra=0):
        if unit:
            return predict(v, nbytes, extra)
        lat, bw = net.get(v.node, (a.lat_ms, B))
        return a.w_c * v.s_hat + a.w_q * (v.n + extra) * v.s_hat + a.w_n * (lat + nbytes / bw)

    rr = [0]

    def plan(sizes, age=0.0):
        live = [
            v for v in list(nodes.values())
            if v.alive and (a.workers is None or v.node in a.workers)
        ]
        if not live:
            return (None, None, -1)
        extra = dict.fromkeys((v.node for v in live), 0)
        got, worst = ([], 0.0)
        if a.policy in ("round_robin", "earliest_finish"):
            live_s = sorted(live, key=lambda x: x.node)
            for b in sizes:
                if a.policy == "round_robin":
                    v = live_s[rr[0] % len(live_s)]
                    rr[0] += 1
                else:
                    v = min(live, key=lambda x: cost(x, b, extra[x.node]))
                worst = max(worst, predict(v, b, extra[v.node]))
                cap = caps.get(v.node, a.cap)
                if cap > 0 and v.n + extra[v.node] >= cap:
                    return (None, worst + merge_ms[0], -1)
                extra[v.node] += 1
                got.append(v)
            return (got, worst + merge_ms[0], -1)
        pv, t = (None, now_ms())
        if a.probe_s > 0:
            pv = next((v for v in live
                       if v.n == 0 and predict(v, sizes[0]) > D and (t - v.t_last >= a.probe_s *
                                                                     1000.0)), None)
        for i, b in enumerate(sizes):
            if i == 0 and pv is not None:
                v = pv
                if len(sizes) == 1:
                    worst = predict(v, b)
            else:
                c = [(predict(v, b, extra[v.node]), v) for v in live]
                c = [q for q in c if q[0] + age <= D] or c
                p, v = min(
                    c, key=lambda q:
                    (q[0] if unit else cost(q[1], b, extra[q[1].node])) / D + a.gamma * q[1].bg)
                worst = max(worst, p)
            extra[v.node] += 1
            got.append(v)
        pred = worst + merge_ms[0]
        if pred + age > D and (not (pv is not None and len(sizes) == 1)):
            return (None, pred, -1)
        return (got, pred, 0 if pv is not None else -1)

    def merger():
        while True:
            key, rec = merge_q.get()
            t0 = time.perf_counter()
            parts = [np.frombuffer(p, np.float32).reshape(-1, 6) for p in rec["dets"]]
            box = []
            for (x, y, _), d in zip(rec["tiles"], parts):
                q = np.empty((len(d), 5), np.float32)
                q[:, 0], q[:, 1] = (d[:, 0] + x, d[:, 1] + y)
                q[:, 2], q[:, 3], q[:, 4] = (q[:, 0] + d[:, 2], q[:, 1] + d[:, 3], d[:, 4])
                box.append(q)
            box = np.concatenate(box)
            k = merge(box[:, :4], box[:, 4])
            m = (time.perf_counter() - t0) * 1000.0
            t = now_ms()
            merge_ms[0] = (1 - a.ewma) * merge_ms[0] + a.ewma * m
            rec.update(node="multi", t_result=t, lat_coord_ms=t - rec["t_coord_recv"],
                       lat_e2e_ms=t - rec["t_capture_src"], ndet=len(k), merge_ms=round(
                           m, 3), spread_ms=round(rec["t_last"] - rec["t_first"], 3))
            flog.row(rec)
            mlog.row(
                dict(src=rec["src"], frame=rec["frame"], K=rec["K"], n_before=len(box),
                     n_after=len(k), merge_ms=round(m, 3)))
            if dlog:
                o = box[k]
                dlog.write(
                    json.dumps(
                        dict(
                            src=rec["src"], frame=rec["frame"], file=rec["file"], dets=[[
                                round(float(z), 3) for z in (r[0], r[1], r[2] - r[0], r[3] - r[1])
                            ] + [round(float(r[4]), 5)] for r in o])) + "\n")
            with plock:
                pending.pop(key, None)

    threading.Thread(target=merger, daemon=True).start()

    def agent_loop(sock, node):
        v = nodes[node]
        try:
            while True:
                h, pay = recv_msg(sock)
                t = now_ms()
                if h["type"] == "state":
                    v.util, v.bg = (h["gpu_util"], h["bg"])
                    slog.row(
                        dict(t_coord=t, node=node, gpu_util=h["gpu_util"], own_busy=h["own_busy"],
                             bg=h["bg"], qlen=h["qlen"], gpu_freq=h["gpu_freq"],
                             gpu_temp=h["gpu_temp"], n_outstanding=v.n, s_hat=round(v.s_hat, 3)))
                elif h["type"] == "result":
                    s_new = min(h["infer_ms"], a.s_clip_ms) if a.s_clip_ms > 0 else h["infer_ms"]
                    key, i = ((h["src"], h["frame"]), h["tile"])
                    with plock:
                        rec = pending.get(key)
                        v.n -= 1
                        v.s_hat = (1 - a.ewma) * v.s_hat + a.ewma * s_new
                        v.t_last = t
                        if rec:
                            rec["dets"][i] = bytes(pay)
                            rec["left"] -= 1
                            rec["infer_ms"] = rec.get("infer_ms", 0.0) + h["infer_ms"]
                            rec["queue_ms"] = max(rec.get("queue_ms", 0.0),
                                                  h["t_start"] - h["t_agent_recv"])
                            rec["t_agent_recv"] = min(rec.get("t_agent_recv", 1e18),
                                                      h["t_agent_recv"])
                            rec["t_start"] = min(rec.get("t_start", 1e18), h["t_start"])
                            rec["t_end"] = max(rec.get("t_end", 0.0), h["t_end"])
                            rec["t_first"] = min(rec.get("t_first", 1e18), t)
                            rec["t_last"] = t
                            done = rec["left"] == 0
                    if rec:
                        tlog.row(
                            dict(src=h["src"], frame=h["frame"], tile=i, node=node,
                                 bytes=rec["tiles"][i][2], t_send=rec["t_send"],
                                 t_agent_recv=h["t_agent_recv"],
                                 t_start=h["t_start"], t_end=h["t_end"], s_ms=round(
                                     h["infer_ms"], 3), t_back=t, probe=int(rec["probe_i"] == i)))
                        if done:
                            merge_q.put((key, rec))
        except ConnectionError:
            v.alive = False
            print(f"node {node} disconnected")

    def source_loop(sock, src):
        try:
            while True:
                h, p = recv_msg(sock)
                if h["type"] == "eos":
                    sources_done.add(src)
                    return
                t = now_ms()
                rec = dict(frame=h["frame"], src=src, bytes=len(p), t_capture_src=h["t_capture"],
                           t_coord_recv=t)
                tl = h["tiles"]
                rec.update(K=len(tl), tiles=tl, file=h.get("file"))
                with plock:
                    got, pred, pi = plan([q[2] for q in tl],
                                         max(0.0, t - h["t_capture"]) if a.age else 0.0)
                    rec["pred_ms"] = None if pred is None else round(pred, 3)
                    if got is None:
                        rec["decision"] = "reject"
                    else:
                        rec.update(decision="send", node="multi", probe=int(pi >= 0), probe_i=pi,
                                   left=len(tl), dets=[b""] * len(tl), t_send=t)
                        for v in got:
                            v.t_last = t
                            v.n += 1
                        pending[src, h["frame"]] = rec
                if got is None:
                    flog.row(rec)
                    continue
                o = 0
                for i, (v, q) in enumerate(zip(got, tl)):
                    part = bytes(p[o:o + q[2]])
                    o += q[2]
                    hdr = dict(type="frame", frame=h["frame"], src=src, tile=i)
                    if v.txq is not None:
                        v.txq.put((hdr, part))
                    else:
                        try:
                            send_msg(v.sock, v.lock, hdr, part)
                        except OSError:
                            v.alive = False
        except (ConnectionError, OSError):
            if not a.reconnectable:
                sources_done.add(src)

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.bind, a.port))
    srv.listen(64)
    print(f"coordinator: port {a.port}, policy {a.policy}, out={out}")
    clients = []
    pace = {k: float(x) for k, x in (q.split("=") for q in a.pace.split(","))} if a.pace else {}

    def hb_one(c, lk):
        while True:
            time.sleep(a.hb_s)
            try:
                send_msg(c, lk, dict(type="hb", t=now_ms()))
            except OSError:
                return

    def add_client(c, lk):
        if a.isolate:
            threading.Thread(target=hb_one, args=(c, lk), daemon=True).start()
        else:
            clients.append((c, lk))

    prim_ok = [bool(a.primary)]
    took = [not a.primary]

    def watch_primary():
        while not took[0]:
            try:
                w = socket.create_connection((a.primary, a.port), timeout=1.0)
                w.settimeout(3 * a.hb_s)
                send_msg(w, threading.Lock(), dict(type="hello", role="watch", node="standby"))
                while True:
                    recv_msg(w)
                    prim_ok[0] = True
            except (OSError, ConnectionError):
                if prim_ok[0]:
                    print(f"t={now_ms():.1f} standby lost the primary {a.primary}", flush=True)
                prim_ok[0] = False
                time.sleep(0.1)

    if a.primary:
        threading.Thread(target=watch_primary, daemon=True).start()

    def acceptor():
        while True:
            c, _ = srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            h, _ = recv_msg(c)
            if h["role"] == "watch":
                add_client(c, threading.Lock())
                continue
            if not took[0]:
                t_wait = time.time() + 0.3
                while prim_ok[0] and time.time() < t_wait:
                    time.sleep(0.01)
                if prim_ok[0]:
                    print(f"t={now_ms():.1f} standby redirects: {h}", flush=True)
                    c.close()
                    continue
                took[0] = True
                print(f"t={now_ms():.1f} standby took over the coordinator role", flush=True)
            if h["role"] == "agent":
                v = NodeView(h["node"], c, a.s0_ms)
                if h["node"] in pace:
                    c.setsockopt(socket.SOL_SOCKET, 47, int(pace[h["node"]] * 1000000.0 / 8))
                if a.isolate:
                    v.start_tx()
                nodes[h["node"]] = v
                add_client(c, v.lock)
                threading.Thread(target=agent_loop, args=(c, h["node"]), daemon=True).start()
                print("agent", h["node"], f"t={now_ms():.1f}", flush=True)
            else:
                add_client(c, threading.Lock())
                threading.Thread(target=source_loop, args=(c, h["src"]), daemon=True).start()
                print("source", h["src"], f"t={now_ms():.1f}", flush=True)

    def heartbeat():
        while True:
            time.sleep(a.hb_s)
            for c, lk in list(clients):
                try:
                    send_msg(c, lk, dict(type="hb", t=now_ms()))
                except OSError:
                    pass

    threading.Thread(target=acceptor, daemon=True).start()
    threading.Thread(target=heartbeat, daemon=True).start()
    t_end = time.time() + a.max_s
    while time.time() < t_end:
        time.sleep(0.5)
        if len(sources_done) >= nsrc_expected:
            break
    t_drain = time.time() + 5
    while pending and time.time() < t_drain:
        time.sleep(0.1)
    with plock:
        for rec in pending.values():
            rec["decision"] = "lost"
            flog.row(rec)
    for v in list(nodes.values()):
        if not v.lock.acquire(timeout=1.0):
            continue
        v.lock.release()
        try:
            v.sock.settimeout(1.0)
            send_msg(v.sock, v.lock, dict(type="stop"))
        except OSError:
            pass
    for q in (tlog, mlog):
        q.close()
    if dlog:
        dlog.close()
    print("coordinator finished", flush=True)

def run_source(a):
    frames = sorted(Path(a.frames).glob("*.jpg" if a.live else "*.tls"))[::a.step]
    if not frames:
        sys.exit(f"no frames in {a.frames}")
    if a.live:
        from tile_cutter import make_cutter, pack_tiles

        cut_tiles = make_cutter(a.live)
        for f in frames[:10]:
            cut_tiles(f.read_bytes())
    out = Path(a.out)
    log = CsvLog(out / f"frames_src{a.src}.csv", [
        "frame", "file", "t_capture", "passed", "score", "m", "o", "bytes", "filter_ms", "sent",
        "coord"
    ])
    hosts = a.coord_hosts.split(",") if a.coord_hosts else [a.coord_host]
    st = dict(sock=None, lock=threading.Lock(), idx=0, ok=False, last_hb=time.time(), dead=set())

    def connect(start_idx):
        k = start_idx
        while True:
            host = hosts[k % len(hosts)]
            if host in st["dead"] and len(st["dead"]) < len(hosts):
                k += 1
                continue
            try:
                s_ = socket.create_connection((host, a.coord_port), timeout=1.0)
                s_.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s_.settimeout(a.hb_timeout if len(hosts) > 1 else None)
                lk = threading.Lock()
                send_msg(s_, lk, dict(type="hello", role="source", src=a.src))
                st.update(sock=s_, lock=lk, idx=k % len(hosts), ok=True, last_hb=time.time())
                print(f"source {a.src}: t={now_ms():.1f} connected to {host}", flush=True)
                return
            except OSError:
                k += 1
                time.sleep(0.1)

    def failover(reason, sock=None):
        if not st["ok"] or st.get("done") or (sock is not None and sock is not st["sock"]):
            return
        st["ok"] = False
        st["dead"].add(hosts[st["idx"]])
        print(f"source {a.src}: t={now_ms():.1f} FAILOVER ({reason}) from {hosts[st['idx']]}",
              flush=True)
        try:
            st["sock"].close()
        except OSError:
            pass
        threading.Thread(target=connect, args=(st["idx"] + 1, ), daemon=True).start()

    def hb_reader():
        while True:
            if not st["ok"]:
                time.sleep(0.02)
                continue
            sock = st["sock"]
            try:
                recv_msg(sock)
                st["last_hb"] = time.time()
            except (socket.timeout, TimeoutError):
                if sock is st["sock"]:
                    failover("no heartbeat", sock)
            except (ConnectionError, OSError):
                if sock is st["sock"] and len(hosts) > 1:
                    failover("connection closed", sock)
                elif sock is st["sock"]:
                    time.sleep(0.5)

    connect(0)
    threading.Thread(target=hb_reader, daemon=True).start()
    period = 1.0 / a.fps
    n_total = len(frames) if a.once else int(a.duration * a.fps)
    t0 = a.t0_ms / 1000 if a.t0_ms else time.time() + a.offset_s
    shifts = [float(q) / 1000 for q in a.shifts_ms.split(",")] if a.shifts_ms else [0.0]
    nb = -(-n_total // len(shifts))
    if a.t0_ms:
        print(
            f"source {a.src}: margin before the first frame"
            f" {(t0 + shifts[0] - time.time()) * 1000:.0f} ms", flush=True)
    for i in range(n_total):
        target = t0 + (i + i // nb) * period + shifts[i // nb]
        dt = target - time.time()
        if dt > 0:
            time.sleep(dt)
        fp = frames[(a.start + i) % len(frames)]
        if a.live:
            jpg = fp.read_bytes()
            tc = now_ms()
            head, data = pack_tiles(*cut_tiles(jpg))
            fms = now_ms() - tc
        else:
            head, data = read_tls(fp)
            tc = now_ms()
            fms = 0.0
        passed = True
        sent = 0
        if passed and st["ok"]:
            sock, lk = (st["sock"], st["lock"])
            try:
                send_msg(
                    sock, lk,
                    dict(type="frame", frame=i, t_capture=tc, tiles=head["tiles"], file=fp.stem),
                    data)
                sent = 1
            except OSError:
                if len(hosts) > 1:
                    failover("send error", sock)
        log.row(
            dict(frame=i, file=fp.name, t_capture=tc, passed=int(passed),
                 bytes=len(data) if passed else 0, filter_ms=round(
                     fms, 3), sent=sent, coord=st["idx"]))
    t_wait = time.time() + 10
    while not st["ok"] and time.time() < t_wait:
        time.sleep(0.05)
    st["done"] = True
    try:
        send_msg(st["sock"], st["lock"], dict(type="eos"))
    except OSError:
        pass
    time.sleep(1)
    print(f"source {a.src}: sent, frames {n_total}")

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("agent")
    g.add_argument("--node", required=True)
    g.add_argument("--coord-host", required=True)
    g.add_argument("--coord-port", type=int, default=5600)
    g.add_argument("--coord-hosts", default=None)
    g.add_argument("--hb-timeout", type=float, default=1.0)
    g.add_argument("--engine", default="yolov8s.engine")
    g.add_argument("--imgsz", type=int, default=640)
    g.add_argument("--report-s", type=float, default=2.0)
    g.add_argument("--mock", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("coordinator")
    c.add_argument("--port", type=int, default=5600)
    c.add_argument("--policy", choices=["round_robin", "earliest_finish", "proposed"],
                   required=True)
    c.add_argument("--fog", default=None)
    c.add_argument("--workers", default=None)
    c.add_argument("--sources", type=int, required=True)
    c.add_argument("--deadline-ms", type=float, default=100.0)
    c.add_argument("--gamma", type=float, default=0.2)
    c.add_argument("--cap", type=int, default=0)
    c.add_argument("--caps", default=None)
    c.add_argument("--probe-s", type=float, default=0.0)
    c.add_argument("--s-clip-ms", type=float, default=0.0)
    c.add_argument("--net", default=None)
    c.add_argument("--w-c", type=float, default=1.0)
    c.add_argument("--w-q", type=float, default=1.0)
    c.add_argument("--w-n", type=float, default=1.0)
    c.add_argument("--primary", default=None)
    c.add_argument("--age", action="store_true")
    c.add_argument("--isolate", action="store_true")
    c.add_argument("--pace", default=None)
    c.add_argument("--s0-ms", type=float, default=15.0)
    c.add_argument("--merge0-ms", type=float, default=2.0)
    c.add_argument("--save-dets", action="store_true")
    c.add_argument("--ewma", type=float, default=0.1)
    c.add_argument("--bw-mbps", type=float, default=900.0)
    c.add_argument("--lat-ms", type=float, default=0.3)
    c.add_argument("--max-s", type=float, default=3600.0)
    c.add_argument("--bind", default="0.0.0.0")
    c.add_argument("--reconnectable", action="store_true")
    c.add_argument("--hb-s", type=float, default=0.25)
    c.add_argument("--out", required=True)
    s = sp.add_parser("source")
    s.add_argument("--src", required=True)
    s.add_argument("--coord-host", required=True)
    s.add_argument("--coord-port", type=int, default=5600)
    s.add_argument("--coord-hosts", default=None)
    s.add_argument("--hb-timeout", type=float, default=1.0)
    s.add_argument("--frames", required=True)
    s.add_argument("--fps", type=float, default=25.0)
    s.add_argument("--duration", type=float, default=120.0)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--offset-s", type=float, default=2.0)
    s.add_argument("--t0-ms", type=float, default=0.0)
    s.add_argument("--shifts-ms", default=None)
    s.add_argument("--step", type=int, default=1)
    s.add_argument("--once", action="store_true")
    s.add_argument("--live", default=None)
    s.add_argument("--out", required=True)
    b = sp.add_parser("prep")
    b.add_argument("--frames", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--jobs", type=int, default=4)
    b = sp.add_parser("measure")
    b.add_argument("--frames", required=True)
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "coordinator" and a.workers:
        a.workers = set(a.workers.split(","))
    {
        "agent": run_agent, "coordinator": run_coordinator, "source": run_source,
        "prep": run_prep, "measure": run_measure
    }[a.cmd](a)

if __name__ == "__main__":
    main()
