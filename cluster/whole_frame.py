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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

CONF, IOU_IN = (0.25, 0.7)

def input_size(h, w):
    return ((h + 31) // 32 * 32, (w + 31) // 32 * 32)

def preprocess_strips(c, x, pool, n):
    import cv2

    H = c.shape[0]
    b = [H * i // n for i in range(n + 1)]

    def strip(i):
        x[:, :, b[i]:b[i + 1]] = cv2.dnn.blobFromImage(c[b[i]:b[i + 1]], scalefactor=1.0 / 255.0,
                                                       swapRB=True)

    list(pool.map(strip, range(n)))
    return x

def load_engines(folder, only=None, threads=1):
    import cv2
    from trt_runner import TRTDetector

    pool = ThreadPoolExecutor(threads) if threads > 1 else None

    class WholeFrameDetector(TRTDetector):
        def preprocess(self, img):
            H, W = self.bufs[self.inp][0].shape[2:]
            h, w = img.shape[:2]
            assert h <= H and w <= W, (img.shape, H, W)
            top, left = ((H - h) // 2, (W - w) // 2)
            c = cv2.copyMakeBorder(img, top, H - h - top, left, W - w - left, cv2.BORDER_CONSTANT,
                                   value=(114, 114, 114))
            dt = self.bufs[self.inp][0].dtype
            if threads > 1:
                if getattr(self, "xbuf", None) is None:
                    self.xbuf = np.empty((1, 3, H, W), dt)
                x = preprocess_strips(c, self.xbuf, pool, threads)
            else:
                x = cv2.dnn.blobFromImage(c, scalefactor=1.0 / 255.0, swapRB=True)
            self.offset = (left, top, w, h)
            return (x if x.dtype == dt else x.astype(dt), 1.0, left, top)

        def postprocess(self, out):
            return to_frame(super().postprocess(out), *self.offset)

    m = {}
    for f in sorted(Path(folder).glob("yolov8s_*x*.engine")):
        k = tuple((int(q) for q in f.stem.split("_")[1].split("x")))
        if only is None or k == only:
            m[k] = WholeFrameDetector(str(f), conf=CONF, iou=IOU_IN, classes=(0, ))
    if not m:
        sys.exit(f"no engines in {folder}")
    return m

def to_frame(d, left, top, w, h):
    if len(d):
        x0, y0 = (np.clip(d[:, 0] - left, 0, w), np.clip(d[:, 1] - top, 0, h))
        x1, y1 = (np.clip(d[:, 0] + d[:, 2] - left, 0, w), np.clip(d[:, 1] + d[:, 3] - top, 0, h))
        d[:, 0], d[:, 1], d[:, 2], d[:, 3] = (x0, y0, x1 - x0, y1 - y0)
    return d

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
    def __init__(self, path, fields):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        self.w.writeheader()
        self.lock = threading.Lock()

    def row(self, d):
        with self.lock:
            self.w.writerow(d)
            self.f.flush()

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

def run_agent(a):
    import cv2

    model = None
    if not a.mock:
        model = load_engines(a.engines, threads=a.prep_threads)
        for (H, W), m in model.items():
            dummy = np.zeros((H, W, 3), np.uint8)
            for _ in range(20):
                m.detect(dummy)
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
                H, W = input_size(h["wh"][1], h["wh"][0])
                time.sleep(
                    max(0.0, rng.gauss(a.mock, a.mock * 0.05)) * H * W / (1088 * 1920) / 1000.0)
                det = np.zeros((3, 6), np.float32)
            else:
                img = cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR)
                det = model[input_size(*img.shape[:2])].detect(img)
            t1 = now_ms()
            with busy_lock:
                busy_ms[0] += t1 - t0
            send_cur(
                ep,
                dict(type="result", frame=h["frame"], src=h["src"], node=a.node, sz=h["sz"],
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
        self.s_sz = {}
        self.n_sz = {}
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
        "t_start", "t_end", "ndet", "probe", "file", "sz"
    ])
    dlog = open(out / "dets.jsonl", "w", encoding="utf-8") if a.save_dets else None
    s0_sz = ({k: float(x)
              for k, x in (q.split("=") for q in a.s0_sizes.split(","))} if a.s0_sizes else {})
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
    cur = [""]

    def s_of(v, z):
        return v.s_sz.get(z, s0_sz.get(z, a.s0_ms))

    def predict(v, nbytes):
        lat, bw = net.get(v.node, (a.lat_ms, B))
        if a.by_size:
            return (lat + nbytes / bw + s_of(v, cur[0]) + sum((k * s_of(v, z)
                                                               for z, k in v.n_sz.items())))
        return lat + nbytes / bw + (v.n + 1) * v.s_hat

    def cost(v, nbytes):
        if unit:
            return predict(v, nbytes)
        lat, bw = net.get(v.node, (a.lat_ms, B))
        return a.w_c * v.s_hat + a.w_q * v.n * v.s_hat + a.w_n * (lat + nbytes / bw)

    rr = [0]

    def choose(nbytes, age=0.0):
        live = [
            v for v in list(nodes.values())
            if v.alive and (a.workers is None or v.node in a.workers)
        ]
        if not live:
            return (None, None)
        if a.policy == "rigid":
            v = nodes.get(a.fog)
            return (v, predict(v, nbytes)) if v and v.alive else (None, None)
        if a.policy in ("least_loaded", "least_outstanding", "round_robin", "earliest_finish"):
            if a.policy == "least_loaded":
                v = min(live, key=lambda x: (x.util, x.n))
            elif a.policy == "least_outstanding":
                v = min(live, key=lambda x: (x.n, x.node))
            elif a.policy == "round_robin":
                live_s = sorted(live, key=lambda x: x.node)
                v = live_s[rr[0] % len(live_s)]
                rr[0] += 1
            else:
                v = min(live, key=lambda x: cost(x, nbytes))
            cap = caps.get(v.node, a.cap)
            if cap > 0 and v.n >= cap:
                return (None, predict(v, nbytes))
            return (v, predict(v, nbytes))
        preds = [(predict(v, nbytes), v) for v in live]
        if a.probe_s > 0:
            t = now_ms()
            for p, v in preds:
                if p > D and v.n == 0 and (t - v.t_last >= a.probe_s * 1000.0):
                    v.probe = True
                    return (v, p)
        feas = [(p, v) for p, v in preds if p + age <= D]
        if not feas:
            return (None, min((p for p, _ in preds)))
        p, v = min(feas, key=lambda t: (t[0]
                                        if unit else cost(t[1], nbytes)) / D + a.gamma * t[1].bg)
        return (v, p)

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
                    with plock:
                        rec = pending.pop((h["src"], h["frame"]), None)
                        v.n -= 1
                        s_new = (min(h["infer_ms"], a.s_clip_ms)
                                 if a.s_clip_ms > 0 else h["infer_ms"])
                        v.s_hat = (1 - a.ewma) * v.s_hat + a.ewma * s_new
                        z = h["sz"]
                        v.n_sz[z] = v.n_sz.get(z, 1) - 1
                        v.s_sz[z] = (1 - a.ewma) * s_of(v, z) + a.ewma * s_new
                        v.t_last = t
                    if rec:
                        rec.update(t_result=t, lat_coord_ms=t - rec["t_coord_recv"],
                                   lat_e2e_ms=t - rec["t_capture_src"], infer_ms=h["infer_ms"],
                                   queue_ms=h["t_start"] - h["t_agent_recv"],
                                   t_agent_recv=h["t_agent_recv"], t_start=h["t_start"],
                                   t_end=h["t_end"], ndet=h["ndet"])
                        flog.row(rec)
                        if dlog:
                            dlog.write(
                                json.dumps(
                                    dict(
                                        src=rec["src"], frame=rec["frame"], file=rec["file"],
                                        dets=[[round(float(q), 3)
                                               for q in d[:4]] + [round(float(d[4]), 5)]
                                              for d in np.frombuffer(pay, np.float32).reshape(
                                                  -1, 6)])) + "\n")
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
                           t_coord_recv=t, file=h["file"], sz=h["sz"])
                with plock:
                    cur[0] = h["sz"]
                    v, pred = choose(len(p), max(0.0, t - h["t_capture"]) if a.age else 0.0)
                    rec["pred_ms"] = None if pred is None else round(pred, 3)
                    if v is None:
                        rec["decision"] = "reject"
                    else:
                        rec.update(decision="send", node=v.node, probe=int(v.probe))
                        v.probe = False
                        v.t_last = t
                        v.n += 1
                        v.n_sz[h["sz"]] = v.n_sz.get(h["sz"], 0) + 1
                        pending[src, h["frame"]] = rec
                if v is None:
                    flog.row(rec)
                else:
                    hdr = dict(type="frame", frame=h["frame"], src=src, sz=h["sz"], wh=h["wh"])
                    if v.txq is not None:
                        v.txq.put((hdr, p))
                    else:
                        try:
                            send_msg(v.sock, v.lock, hdr, p)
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
    if dlog:
        dlog.close()
    print("coordinator finished", flush=True)

def run_source(a):
    import cv2

    frames = sorted(Path(a.frames).glob("*.jpg"))[::a.step]
    if not frames:
        sys.exit(f"no *.jpg in {a.frames}")
    hh, ww = cv2.imread(str(frames[0])).shape[:2]
    sz = "%dx%d" % input_size(hh, ww)
    obj = None
    if a.filter == "ours" and a.obj_engine:
        from trt_runner import TRTDetector

        obj = TRTDetector(a.obj_engine, classes=(0, ))
    mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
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
    acc = 0.0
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
        data = fp.read_bytes()
        tc = now_ms()
        m = o = score = None
        tf0 = time.perf_counter()
        if a.filter == "none":
            passed = True
        elif a.filter == "uniform":
            acc += a.p
            passed = acc >= 1.0
            if passed:
                acc -= 1.0
        else:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            small = cv2.resize(img, (640, int(round(h * 640 / w))), interpolation=cv2.INTER_AREA)
            fg = mog.apply(small)
            m = min(1.0, np.count_nonzero(fg) / fg.size / a.m_ref)
            if obj is not None:
                o = obj.max_conf(img)
                score = a.w_m * m + (1 - a.w_m) * o
            else:
                score = m
            passed = score > a.theta
        fms = (time.perf_counter() - tf0) * 1000.0
        sent = 0
        if passed and st["ok"]:
            sock, lk = (st["sock"], st["lock"])
            try:
                send_msg(
                    sock, lk,
                    dict(type="frame", frame=i, t_capture=tc, file=fp.stem, sz=sz, wh=[ww, hh]),
                    data)
                sent = 1
            except OSError:
                if len(hosts) > 1:
                    failover("send error", sock)
        log.row(
            dict(frame=i, file=fp.name, t_capture=tc, passed=int(passed), score=score, m=m, o=o,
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

def meminfo():
    return {l.split(":")[0]: int(l.split()[1]) / 1024 for l in open("/proc/meminfo")}

def run_timing(a):
    import cv2

    H, W = (int(q) for q in a.input_size.split("x"))
    encoded = [
        np.frombuffer(f.read_bytes(), np.uint8) for f in sorted(Path(a.frames).glob("*.jpg"))
    ]
    m0 = meminfo()["MemAvailable"]
    m = load_engines(a.engines, only=(H, W), threads=a.prep_threads)[H, W]
    T, nd = ([], [])
    for i in range(a.warm + a.n):
        t0 = time.perf_counter()
        img = cv2.imdecode(encoded[i % len(encoded)], cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        x, *_ = m.preprocess(img)
        t2 = time.perf_counter()
        o = m.infer_raw(x)
        t3 = time.perf_counter()
        d = m.postprocess(o)
        t4 = time.perf_counter()
        if i >= a.warm:
            T.append([(t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0,
                      (t4 - t3) * 1000.0, (t4 - t0) * 1000.0])
            nd.append(len(d))
    T = np.array(T)
    assert input_size(*img.shape[:2]) == (H, W), "unexpected frame size"
    mi = meminfo()
    r = dict(
        node=a.node, input_size=a.input_size, n=len(T), frames=len(encoded), boxes=float(
            np.mean(nd)), memory_mib=round(m0 - mi["MemAvailable"], 1), free_mib=round(
                mi["MemAvailable"], 1), total_mib=round(mi["MemTotal"], 1),
        rss_mib=round(
            int(re.search("VmHWM:\\s+(\\d+)",
                          Path("/proc/self/status").read_text()).group(1)) / 1024, 1))
    for i, k in enumerate(("decode", "preprocess", "inference", "postprocess", "total")):
        r[k] = dict(median=round(float(np.median(T[:, i])), 3), mean=round(
            float(T[:, i].mean()), 3), p95=round(float(np.percentile(T[:, i], 95)), 3))
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False))
    print(json.dumps(r, ensure_ascii=False))

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("agent")
    g.add_argument("--node", required=True)
    g.add_argument("--coord-host", required=True)
    g.add_argument("--coord-port", type=int, default=5600)
    g.add_argument("--coord-hosts", default=None)
    g.add_argument("--hb-timeout", type=float, default=1.0)
    g.add_argument("--engines", default="engines16")
    g.add_argument("--prep-threads", type=int, default=1)
    g.add_argument("--report-s", type=float, default=2.0)
    g.add_argument("--mock", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("coordinator")
    c.add_argument("--port", type=int, default=5600)
    c.add_argument(
        "--policy", choices=[
            "rigid", "least_loaded", "least_outstanding", "round_robin", "earliest_finish",
            "proposed"
        ], required=True)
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
    c.add_argument("--s0-ms", type=float, default=25.0)
    c.add_argument("--by-size", action="store_true")
    c.add_argument("--s0-sizes", default=None)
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
    s.add_argument("--filter", choices=["none", "uniform", "ours"], default="none")
    s.add_argument("--p", type=float, default=0.8)
    s.add_argument("--theta", type=float, default=0.5)
    s.add_argument("--w-m", type=float, default=0.6)
    s.add_argument("--m-ref", type=float, default=0.05)
    s.add_argument("--obj-engine", default=None)
    s.add_argument("--out", required=True)
    b = sp.add_parser("timing")
    b.add_argument("--node", required=True)
    b.add_argument("--input-size", required=True)
    b.add_argument("--frames", required=True)
    b.add_argument("--engines", default="engines16")
    b.add_argument("--prep-threads", type=int, default=1)
    b.add_argument("--warm", type=int, default=50)
    b.add_argument("--n", type=int, default=500)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "coordinator" and a.policy == "rigid" and (not a.fog):
        sys.exit("rigid requires --fog")
    if a.cmd == "coordinator" and a.workers:
        a.workers = set(a.workers.split(","))
    {
        "agent": run_agent, "coordinator": run_coordinator, "source": run_source,
        "timing": run_timing
    }[a.cmd](a)

if __name__ == "__main__":
    main()
