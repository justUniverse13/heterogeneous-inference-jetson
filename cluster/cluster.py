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
    import numpy as np

    model = None
    if not a.mock:
        from trt_runner import TRTDetector

        model = TRTDetector(a.engine, classes=(0, ))
        dummy = np.zeros((1080, 1920, 3), np.uint8)
        for _ in range(20):
            model.detect(dummy)
    tegra = Tegra()
    hosts = a.coord_hosts.split(",") if a.coord_hosts else [a.coord_host]
    st = dict(sock=None, lock=threading.Lock(), epoch=0, idx=0, dead=set())
    q = queue.Queue()
    order = queue.Queue()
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
                if a.decode_threads > 0:
                    slot = dict(ep=st["epoch"], h=h, p=p, ready=threading.Event())
                    order.put(slot)
                    q.put(slot)
                else:
                    q.put((st["epoch"], h, p))
            elif h["type"] == "stop":
                os._exit(0)

    def send_cur(epoch, header):
        if epoch != st["epoch"]:
            return
        try:
            send_msg(st["sock"], st["lock"], header)
        except OSError:
            pass

    def worker():
        while True:
            ep, h, p = q.get()
            if ep != st["epoch"]:
                continue
            t0 = now_ms()
            ndet = 0
            if model is None:
                time.sleep(max(0.0, rng.gauss(a.mock, a.mock * 0.05)) / 1000.0)
            else:
                img = cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR)
                ndet = int(len(model.detect(img)))
            t1 = now_ms()
            with busy_lock:
                busy_ms[0] += t1 - t0
            send_cur(
                ep,
                dict(type="result", frame=h["frame"], src=h["src"], node=a.node,
                     t_agent_recv=h["t_agent_recv"], t_start=t0, t_end=t1, infer_ms=t1 - t0,
                     ndet=ndet))

    def decoder():
        rnd = random.Random(threading.get_ident())
        while True:
            c = q.get()
            if c["ep"] != st["epoch"]:
                continue
            c["t0"] = now_ms()
            if model is None:
                time.sleep(max(0.0, rnd.gauss(a.mock_dec, a.mock_dec * 0.05)) / 1000.0)
            else:
                img = cv2.imdecode(np.frombuffer(c["p"], np.uint8), cv2.IMREAD_COLOR)
                c["x"] = model.preprocess(img)[0]
            c["p"] = None
            c["dec_ms"] = now_ms() - c["t0"]
            c["ready"].set()

    def inferer():
        prev = 0.0
        while True:
            c = order.get()
            while not c["ready"].wait(0.05):
                if c["ep"] != st["epoch"]:
                    break
            if c["ep"] != st["epoch"]:
                continue
            h, t_g = (c["h"], now_ms())
            ndet = 0
            if model is None:
                time.sleep(max(0.0, rng.gauss(a.mock, a.mock * 0.05)) / 1000.0)
            else:
                ndet = int(len(model.postprocess(model.infer_raw(c["x"]))))
            t1 = now_ms()
            with busy_lock:
                busy_ms[0] += t1 - t_g
            send_cur(
                c["ep"],
                dict(type="result", frame=h["frame"], src=h["src"], node=a.node,
                     t_agent_recv=h["t_agent_recv"], t_start=c["t0"], t_end=t1,
                     infer_ms=t1 - c["t0"], work_ms=c["dec_ms"] + t1 - t_g,
                     cycle_ms=t1 - prev if h["t_agent_recv"] <= prev else None, ndet=ndet))
            prev = t1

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
    if a.decode_threads > 0:
        cv2.setNumThreads(1)
        jobs = (reader, inferer, reporter) + (decoder, ) * a.decode_threads
    else:
        jobs = (reader, worker, reporter)
    for fn in jobs:
        threading.Thread(target=fn, daemon=True).start()
    print(f"agent {a.node}: coordinators {hosts}, mock={a.mock}", flush=True)
    while True:
        time.sleep(1)

class NodeView:
    def __init__(self, node, sock, s0):
        self.node, self.sock, self.lock = (node, sock, threading.Lock())
        self.n = 0
        self.s_hat = s0
        self.c_hat = 0.0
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
        "t_start", "t_end", "ndet", "probe", "cycle_ms", "work_ms"
    ])
    slog = CsvLog(out / "states.csv", [
        "t_coord", "node", "gpu_util", "own_busy", "bg", "qlen", "gpu_freq", "gpu_temp",
        "n_outstanding", "s_hat", "c_hat"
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

    def predict(v, nbytes):
        lat, bw = net.get(v.node, (a.lat_ms, B))
        if a.cycle == "sum":
            return lat + nbytes / bw + v.n * v.c_hat + v.s_hat
        if a.cycle == "max":
            return lat + nbytes / bw + max((v.n + 1) * v.c_hat, v.s_hat)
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
                h, _ = recv_msg(sock)
                t = now_ms()
                if h["type"] == "state":
                    v.util, v.bg = (h["gpu_util"], h["bg"])
                    slog.row(
                        dict(t_coord=t, node=node, gpu_util=h["gpu_util"], own_busy=h["own_busy"],
                             bg=h["bg"], qlen=h["qlen"], gpu_freq=h["gpu_freq"],
                             gpu_temp=h["gpu_temp"], n_outstanding=v.n, s_hat=round(
                                 v.s_hat, 3), c_hat=round(v.c_hat, 3)))
                elif h["type"] == "result":
                    with plock:
                        rec = pending.pop((h["src"], h["frame"]), None)
                        v.n -= 1
                    s_raw = (h["work_ms"] if a.cycle == "max" and h.get("work_ms") is not None
                             else h["infer_ms"])
                    s_new = min(s_raw, a.s_clip_ms) if a.s_clip_ms > 0 else s_raw
                    v.s_hat = (1 - a.ewma) * v.s_hat + a.ewma * s_new
                    c_new = h.get("cycle_ms")
                    if c_new is not None:
                        v.c_hat = (1 - a.ewma) * v.c_hat + a.ewma * (min(c_new, a.s_clip_ms) if
                                                                     a.s_clip_ms > 0 else c_new)
                    v.t_last = t
                    if rec:
                        rec.update(t_result=t, lat_coord_ms=t - rec["t_coord_recv"],
                                   lat_e2e_ms=t - rec["t_capture_src"], infer_ms=h["infer_ms"],
                                   queue_ms=h["t_start"] - h["t_agent_recv"],
                                   t_agent_recv=h["t_agent_recv"], t_start=h["t_start"],
                                   t_end=h["t_end"], ndet=h["ndet"], cycle_ms=h.get("cycle_ms"),
                                   work_ms=h.get("work_ms"))
                        flog.row(rec)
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
                with plock:
                    v, pred = choose(len(p), max(0.0, t - h["t_capture"]) if a.age else 0.0)
                    rec["pred_ms"] = None if pred is None else round(pred, 3)
                    if v is None:
                        rec["decision"] = "reject"
                    else:
                        rec.update(decision="send", node=v.node, probe=int(v.probe))
                        v.probe = False
                        v.t_last = t
                        v.n += 1
                        pending[src, h["frame"]] = rec
                if v is None:
                    flog.row(rec)
                else:
                    hdr = dict(type="frame", frame=h["frame"], src=src)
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
                v.c_hat = a.c0_ms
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
    print("coordinator finished", flush=True)

def run_source(a):
    import cv2
    import numpy as np

    frames = sorted(Path(a.frames).glob("*.jpg"))
    if not frames:
        sys.exit(f"no *.jpg in {a.frames}")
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
    n_total = int(a.duration * a.fps)
    t0 = time.time() + a.offset_s
    for i in range(n_total):
        target = t0 + i * period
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
                send_msg(sock, lk, dict(type="frame", frame=i, t_capture=tc), data)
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

def run_bgload(a):
    import numpy as np
    from trt_runner import TRTDetector

    det = TRTDetector(a.engine)
    x, *_ = det.preprocess(np.zeros((640, 640, 3), np.uint8))
    rng = random.Random(a.seed * 1000 + a.node_index)
    out = Path(a.out)
    log = CsvLog(out / f"bgload_node{a.node_index}.csv", ["t_start", "t_end", "level"])
    t_stop = time.time() + a.duration
    while time.time() < t_stop:
        level = rng.choice(a.levels)
        seg = rng.uniform(a.seg_min, a.seg_max)
        ts = now_ms()
        seg_end = time.time() + seg
        while time.time() < seg_end:
            on = 0.05 * level
            t1 = time.time() + on
            while time.time() < t1:
                det.infer_raw(x)
            time.sleep(max(0.0, 0.05 - on))
        log.row(dict(t_start=ts, t_end=now_ms(), level=level))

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
    g.add_argument("--decode-threads", type=int, default=0)
    g.add_argument("--mock-dec", type=float, default=0.0)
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
    c.add_argument("--cycle", choices=["sum", "max"], default=None)
    c.add_argument("--c0-ms", type=float, default=12.0)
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
    s.add_argument("--filter", choices=["none", "uniform", "ours"], default="none")
    s.add_argument("--p", type=float, default=0.8)
    s.add_argument("--theta", type=float, default=0.5)
    s.add_argument("--w-m", type=float, default=0.6)
    s.add_argument("--m-ref", type=float, default=0.05)
    s.add_argument("--obj-engine", default=None)
    s.add_argument("--out", required=True)
    b = sp.add_parser("bgload")
    b.add_argument("--node-index", type=int, required=True)
    b.add_argument("--engine", default="yolov8s.engine")
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--duration", type=float, default=150.0)
    b.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.2, 0.5, 0.8])
    b.add_argument("--seg-min", type=float, default=5.0)
    b.add_argument("--seg-max", type=float, default=20.0)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "coordinator" and a.policy == "rigid" and (not a.fog):
        sys.exit("rigid requires --fog")
    if a.cmd == "coordinator" and a.workers:
        a.workers = set(a.workers.split(","))
    {
        "agent": run_agent, "coordinator": run_coordinator, "source": run_source,
        "bgload": run_bgload
    }[a.cmd](a)

if __name__ == "__main__":
    main()
