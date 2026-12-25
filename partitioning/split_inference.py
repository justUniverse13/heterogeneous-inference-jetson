import argparse, ctypes, json, queue, socket, statistics, struct, threading, time
import numpy as np
import cv2
import tensorrt as trt
from trt_runner import _rt, _ck, _pinned_empty, _H2D, _D2H, TRTDetector

HDR = struct.Struct("!II")

def send_msg(sock, lock, header, payload=b""):
    h = json.dumps(header).encode()
    with lock:
        sock.sendall(HDR.pack(len(h), len(payload)) + h)
        if payload:
            sock.sendall(payload)

def recv_exact(sock, n, buf=None):
    buf = buf if buf is not None else bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if not r:
            raise ConnectionError("closed")
        got += r
    return buf

def recv_msg(sock):
    hl, pl = HDR.unpack(bytes(recv_exact(sock, HDR.size)))
    h = json.loads(bytes(recv_exact(sock, hl)))
    p = recv_exact(sock, pl) if pl else b""
    return (h, p)

class Eng:
    def __init__(self, path):
        lg = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(lg).deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        _ck(_rt.cudaStreamCreate(ctypes.byref(self.stream)), "stream")
        self.ins, self.outs, self.buf = ([], [], {})
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            shp = tuple(self.engine.get_tensor_shape(n))
            dt = trt.nptype(self.engine.get_tensor_dtype(n))
            host, _ = _pinned_empty(shp, dt)
            dev = ctypes.c_void_p()
            _ck(_rt.cudaMalloc(ctypes.byref(dev), host.nbytes), "malloc")
            self.ctx.set_tensor_address(n, dev.value)
            self.buf[n] = (host, dev)
            (self.ins
             if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT else self.outs).append(n)

    def run(self, copy_out=True):
        for n in self.ins:
            h, d = self.buf[n]
            _ck(_rt.cudaMemcpyAsync(d, h.ctypes.data, h.nbytes, _H2D, self.stream), "H2D")
        if not self.ctx.execute_async_v3(self.stream.value):
            raise RuntimeError("execute failed")
        if copy_out:
            for n in self.outs:
                h, d = self.buf[n]
                _ck(_rt.cudaMemcpyAsync(h.ctypes.data, d, h.nbytes, _D2H, self.stream), "D2H")
        _ck(_rt.cudaStreamSynchronize(self.stream), "sync")

    def nbytes(self, names):
        return sum((self.buf[n][0].nbytes for n in names))

def frame_input(eng, img_path):
    det = TRTDetector.__new__(TRTDetector)
    det.imgsz = 640
    det.bufs = {eng.ins[0]: eng.buf[eng.ins[0]]}
    det.inp = eng.ins[0]
    x, *_ = TRTDetector.preprocess(det, cv2.imread(img_path))
    np.copyto(eng.buf[eng.ins[0]][0], x)

def stats(v):
    v = sorted(v)
    return dict(median=statistics.median(v), p95=v[int(0.95 * (len(v) - 1))],
                mean=statistics.fmean(v))

def role_single(a):
    e = Eng(a.engine)
    frame_input(e, a.image)
    for _ in range(a.warmup):
        e.run()
    ts = []
    t0 = time.perf_counter()
    for _ in range(a.frames):
        s = time.perf_counter()
        e.run()
        ts.append((time.perf_counter() - s) * 1000)
    tot = time.perf_counter() - t0
    return dict(role="single", engine=a.engine, frames=a.frames, fps=a.frames / tot,
                t_ms=stats(ts))

def role_b(a):
    e = Eng(a.engine)
    full = Eng(a.full) if a.full else None
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port))
    srv.listen(1)
    print(f"B: suffix {a.engine}, inputs {e.ins}, port {a.port}", flush=True)
    while True:
        c, _ = srv.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        lk = threading.Lock()
        rxq = None
        if a.rx_thread:
            rxq = queue.Queue(maxsize=2)

            def rx_loop(c=c, q=rxq):
                try:
                    while True:
                        m = recv_msg(c)
                        q.put(m)
                        if m[0]["type"] == "stop":
                            return
                except (ConnectionError, OSError):
                    q.put(None)

            threading.Thread(target=rx_loop, daemon=True).start()
        try:
            while True:
                m = rxq.get() if rxq is not None else recv_msg(c)
                if m is None:
                    raise ConnectionError("closed")
                h, p = m
                if h["type"] == "stop":
                    send_msg(c, lk, dict(type="bye"))
                    c.close()
                    return
                tr = time.perf_counter()
                if h["type"] == "tensors":
                    off = 0
                    for n in e.ins:
                        host = e.buf[n][0]
                        nb = host.nbytes
                        host.reshape(-1).view(np.uint8)[:] = np.frombuffer(p, np.uint8, nb, off)
                        off += nb
                    e.run(copy_out=True)
                    out = e.buf[e.outs[0]][0]
                elif h["type"] == "jpeg":
                    img = cv2.imdecode(np.frombuffer(bytes(p), np.uint8), cv2.IMREAD_COLOR)
                    det = TRTDetector.__new__(TRTDetector)
                    det.imgsz = 640
                    det.bufs = {full.ins[0]: full.buf[full.ins[0]]}
                    det.inp = full.ins[0]
                    x, *_ = TRTDetector.preprocess(det, img)
                    np.copyto(full.buf[full.ins[0]][0], x)
                    full.run()
                    out = full.buf[full.outs[0]][0]
                t_b = (time.perf_counter() - tr) * 1000
                send_msg(c, lk, dict(type="ack", i=h["i"], t_b=t_b),
                         out.tobytes() if h.get("want") else b"")
        except ConnectionError:
            continue

def role_a(a):
    e = Eng(a.engine)
    frame_input(e, a.image)
    names = e.outs
    nb = e.nbytes(names)
    s = socket.create_connection((a.peer, a.port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    lk = threading.Lock()
    if a.mode == "verify":
        full = Eng(a.full)
        frame_input(full, a.image)
        full.run()
        ref = full.buf[full.outs[0]][0].copy()
        e.run()
        payload = b"".join((e.buf[n][0].tobytes() for n in names))
        send_msg(s, lk, dict(type="tensors", i=0, want=1), payload)
        h, p = recv_msg(s)
        y = np.frombuffer(bytes(p), ref.dtype).reshape(ref.shape)
        send_msg(s, lk, dict(type="stop"))
        recv_msg(s)
        conf_ref = ref[0, 4]
        conf_y = y[0, 4]
        return dict(role="verify", engine=a.engine, bytes=nb, maxdiff=float(
            np.abs(y.astype(np.float32) - ref.astype(np.float32)).max()), maxdiff_conf=float(
                np.abs(conf_y - conf_ref).max()), n_tensors=len(names))
    total = a.warmup + a.frames
    sem = threading.Semaphore(1 if a.mode == "serial" else a.window)
    t_send = {}
    t_ack = {}
    t_b = {}
    t_pre = []
    t_tx = []

    def rx():
        for _ in range(total):
            h, _p = recv_msg(s)
            t_ack[h["i"]] = time.perf_counter()
            t_b[h["i"]] = h["t_b"]
            sem.release()

    txq = queue.Queue(maxsize=2)

    def tx():
        while True:
            it = txq.get()
            if it is None:
                return
            i, payload = it
            t1 = time.perf_counter()
            send_msg(s, lk, dict(type="tensors", i=i), payload)
            if i >= a.warmup:
                t_tx.append((time.perf_counter() - t1) * 1000)

    th = threading.Thread(target=rx, daemon=True)
    th.start()
    tt = threading.Thread(target=tx, daemon=True)
    tt.start()
    for i in range(total):
        sem.acquire()
        t0 = time.perf_counter()
        e.run()
        payload = b"".join((e.buf[n][0].tobytes() for n in names))
        t1 = time.perf_counter()
        t_send[i] = t0
        txq.put((i, payload))
        if i >= a.warmup:
            t_pre.append((t1 - t0) * 1000)
    txq.put(None)
    tt.join()
    th.join()
    send_msg(s, lk, dict(type="stop"))
    recv_msg(s)
    w0 = a.warmup
    span = t_ack[total - 1] - t_send[w0]
    lat = [(t_ack[i] - t_send[i]) * 1000 for i in range(w0, total)]
    return dict(role="split", engine=a.engine, mode=a.mode, frames=a.frames, bytes=nb,
                n_tensors=len(names), fps=a.frames / span, latency_ms=stats(lat),
                prefix_ms=stats(t_pre), send_ms=stats(t_tx), suffix_ms=stats([
                    t_b[i] for i in range(w0, total)
                ]))

def role_dp(a):
    e = Eng(a.engine)
    jpg = open(a.image, "rb").read()
    s = socket.create_connection((a.peer, a.port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    lk = threading.Lock()
    total = a.warmup + a.frames
    remote = [i for i in range(total) if i % 2]
    sem = threading.Semaphore(a.window)
    done = {}

    def rx():
        for _ in remote:
            h, _p = recv_msg(s)
            done[h["i"]] = time.perf_counter()
            sem.release()

    th = threading.Thread(target=rx, daemon=True)
    th.start()
    det = TRTDetector.__new__(TRTDetector)
    det.imgsz = 640
    det.bufs = {e.ins[0]: e.buf[e.ins[0]]}
    det.inp = e.ins[0]
    t_start = None
    for i in range(total):
        if i == a.warmup:
            t_start = time.perf_counter()
        if i % 2:
            sem.acquire()
            send_msg(s, lk, dict(type="jpeg", i=i), jpg)
        else:
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            x, *_ = TRTDetector.preprocess(det, img)
            np.copyto(e.buf[e.ins[0]][0], x)
            e.run()
            done[i] = time.perf_counter()
    th.join()
    send_msg(s, lk, dict(type="stop"))
    recv_msg(s)
    span = max(done.values()) - t_start
    return dict(role="dp", engine=a.engine, frames=a.frames, fps=a.frames / span,
                jpeg_bytes=len(jpg))

def role_full1(a):
    e = Eng(a.engine)
    jpg = open(a.image, "rb").read()
    det = TRTDetector.__new__(TRTDetector)
    det.imgsz = 640
    det.bufs = {e.ins[0]: e.buf[e.ins[0]]}
    det.inp = e.ins[0]
    t_dec = []
    t_pre = []
    t_inf = []
    tot = []
    for i in range(a.warmup + a.frames):
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        x, *_ = TRTDetector.preprocess(det, img)
        np.copyto(e.buf[e.ins[0]][0], x)
        t2 = time.perf_counter()
        e.run()
        t3 = time.perf_counter()
        if i == a.warmup:
            t_start = t0
        if i >= a.warmup:
            t_dec.append((t1 - t0) * 1000)
            t_pre.append((t2 - t1) * 1000)
            t_inf.append((t3 - t2) * 1000)
            tot.append((t3 - t0) * 1000)
    span = time.perf_counter() - t_start
    return dict(role="full1", engine=a.engine, frames=a.frames, fps=a.frames / span,
                jpeg_bytes=len(jpg), decode_ms=stats(t_dec), preprocess_ms=stats(t_pre),
                infer_ms=stats(t_inf), total_ms=stats(tot))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["single", "a", "b", "dp", "full1"])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--full")
    ap.add_argument("--peer")
    ap.add_argument("--port", type=int, default=6100)
    ap.add_argument("--mode", choices=["serial", "overlap", "verify"], default="overlap")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--rx-thread", action="store_true")
    ap.add_argument("--image", default="frame.jpg")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = {"single": role_single, "a": role_a, "b": role_b, "dp": role_dp,
         "full1": role_full1}[a.role](a)
    if r is not None:
        r["host"] = socket.gethostname()
        r["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(json.dumps(r, ensure_ascii=False))
        if a.out:
            open(a.out, "w").write(json.dumps(r, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
