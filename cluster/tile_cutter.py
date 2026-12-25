import argparse, ctypes as C, ctypes.util, json, os, struct, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from frame_chain import TILE, OVERLAP, JPEG_Q, make_grid_tiles

MCU = {0: (8, 8), 1: (16, 8), 2: (16, 16), 3: (8, 8), 4: (8, 16), 5: (32, 8)}
OP_NONE, OPT_CROP, FLAG_FASTDCT = (0, 4, 2048)

class Region(C.Structure):
    _fields_ = [("x", C.c_int), ("y", C.c_int), ("w", C.c_int), ("h", C.c_int)]

class Transform(C.Structure):
    _fields_ = [("r", Region), ("op", C.c_int), ("options", C.c_int), ("data", C.c_void_p),
                ("customFilter", C.c_void_p)]

def lib():
    for n in ("libturbojpeg.so.0", ctypes.util.find_library("turbojpeg")):
        try:
            L = C.CDLL(n)
            break
        except (OSError, TypeError):
            continue
    else:
        sys.exit("libturbojpeg.so.0 not found: sudo apt install libturbojpeg")
    L.tjInitTransform.restype = C.c_void_p
    L.tjGetErrorStr2.restype, L.tjGetErrorStr2.argtypes = (C.c_char_p, [C.c_void_p])
    L.tjFree.argtypes, L.tjFree.restype = ([C.c_void_p], None)
    L.tjDecompressHeader3.argtypes = [C.c_void_p, C.c_char_p, C.c_ulong
                                      ] + [C.POINTER(C.c_int)] * 4
    L.tjTransform.argtypes = [
        C.c_void_p, C.c_char_p, C.c_ulong, C.c_int,
        C.POINTER(C.c_void_p),
        C.POINTER(C.c_ulong),
        C.POINTER(Transform), C.c_int
    ]
    return L

def block_aligned_grid(w, h, mw=16, mh=16):
    out = []
    for x0, y0, x1, y1 in make_grid_tiles(w, h):
        x, y = (-(-x0 // mw) * mw, -(-y0 // mh) * mh)
        out.append((x, y, min(x + TILE, w), min(y + TILE, h)))
    return out

class LosslessCutter:
    def __init__(self, jobs=1):
        self.L, self.jobs, self.loc = (lib(), jobs, threading.local())
        self.pool = ThreadPoolExecutor(jobs) if jobs > 1 else None

    def h(self):
        if not hasattr(self.loc, "h"):
            self.loc.h = C.c_void_p(self.L.tjInitTransform())
        return self.loc.h

    def read_header(self, d):
        q = [C.c_int() for _ in range(4)]
        if self.L.tjDecompressHeader3(self.h(), d, len(d), *[C.byref(v) for v in q]):
            raise RuntimeError(self.L.tjGetErrorStr2(self.h()).decode())
        return (q[0].value, q[1].value, q[2].value)

    def cut_part(self, d, tiles):
        n = len(tiles)
        buf, size, tr = ((C.c_void_p * n)(), (C.c_ulong * n)(), (Transform * n)())
        for t, (x0, y0, x1, y1) in zip(tr, tiles):
            t.r, t.op, t.options = (Region(x0, y0, x1 - x0, y1 - y0), OP_NONE, OPT_CROP)
        if self.L.tjTransform(self.h(), d, len(d), n, buf, size, tr, 0):
            raise RuntimeError(self.L.tjGetErrorStr2(self.h()).decode())
        out = [(t[0], t[1], C.string_at(buf[i], size[i])) for i, t in enumerate(tiles)]
        for b in buf:
            self.L.tjFree(b)
        return out

    def __call__(self, d):
        w, h, ss = self.read_header(d)
        t = block_aligned_grid(w, h, *MCU[ss])
        if self.pool is None:
            return ((w, h), self.cut_part(d, t))
        k = min(self.jobs, len(t))
        parts = list(self.pool.map(lambda i: self.cut_part(d, t[i::k]), range(k)))
        return ((w, h), sorted((q for p in parts for q in p), key=lambda q: (q[1], q[0])))

class ReencodeCutter:
    def __init__(self, jobs=1):
        import cv2

        self.cv2, self.jobs = (cv2, jobs)
        cv2.setNumThreads(1)
        self.pool = ThreadPoolExecutor(jobs) if jobs > 1 else None

    def encode_one(self, q):
        img, (x0, y0, x1, y1) = q
        return (x0, y0,
                self.cv2.imencode(".jpg", img[y0:y1, x0:x1],
                                  [self.cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes())

    def __call__(self, d):
        img = self.cv2.imdecode(np.frombuffer(d, np.uint8), self.cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        q = [(img, t) for t in make_grid_tiles(w, h)]
        return ((w, h),
                list(self.pool.map(self.encode_one, q) if self.pool else map(self.encode_one, q)))

def make_cutter(method):
    n = int(method[1:])
    return LosslessCutter(n) if method[0] == "b" else ReencodeCutter(n)

def pack_tiles(wh, parts):
    return (dict(w=wh[0], h=wh[1], tiles=[[x, y, len(e)] for x, y, e in parts]), b"".join(
        (e for _, _, e in parts)))

def run_test(a):
    import cv2

    fr = sorted(Path(
        a.frames).glob("*.jpg"))[::max(1,
                                       len(list(Path(a.frames).glob("*.jpg"))) // a.n)][:a.n]
    r1, r4 = (LosslessCutter(1), LosslessCutter(4))
    worst, k = (0, set())
    for f in fr:
        d = f.read_bytes()
        full = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR).astype(int)
        (w, h), p = r1(d)
        assert (w, h) == (full.shape[1], full.shape[0])
        assert [(x, y, e) for x, y, e in p] == r4(d)[1], "one and four threads differ"
        cov = np.zeros((h, w), bool)
        for x, y, e in p:
            t = cv2.imdecode(np.frombuffer(e, np.uint8), cv2.IMREAD_COLOR).astype(int)
            hh, ww = t.shape[:2]
            assert hh <= TILE and ww <= TILE and (x + ww <= w) and (y + hh <= h), (x, y, t.shape)
            m = 2
            worst = max(
                worst,
                int(
                    np.abs(t[m:hh - m, m:ww - m] -
                           full[y + m:y + hh - m, x + m:x + ww - m]).max()))
            cov[y:y + hh, x:x + ww] = True
        assert cov.all(), "grid does not cover the frame"
        xs, ys = (sorted({q[0] for q in p}), sorted({q[1] for q in p}))
        assert all((TILE - (b - c) >= OVERLAP for v in (xs, ys)
                    for c, b in zip(v, v[1:]))), "overlap is too small"
        k.add((w, h, len(p)))
    print(f"frames checked {len(fr)}, sizes and K: {sorted(k)}, largest pixel difference {worst}")
    assert worst <= 1, "tiles differ from the whole frame"

def run_time(a):
    fr = [f.read_bytes() for f in sorted(Path(a.frames).glob("*.jpg"))[:a.n]]
    res = dict(frames=a.frames, n=len(fr), kib=round(np.mean([len(d) for d in fr]) / 1024, 1))
    for s in a.methods.split(","):
        f, t, kb, w = (make_cutter(s), [], [], min(20, len(fr)))
        for i, d in enumerate(fr[:w] + fr):
            t0 = time.perf_counter()
            _, p = f(d)
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= w:
                t.append(dt)
                kb.append(sum((len(e) for _, _, e in p)) / 1024)
            time.sleep(a.pause)
        res[s] = dict(K=len(p), median=round(float(np.median(t)), 2), mean=round(
            float(np.mean(t)), 2), p95=round(float(np.percentile(t, 95)), 2), kib=round(
                float(np.mean(kb)), 1))
        print(s, res[s], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False))

def run_prep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = LosslessCutter(4)
    fr = sorted(Path(a.frames).glob("*.jpg"))
    for p in fr:
        h, data = pack_tiles(*f(p.read_bytes()))
        b = json.dumps(h).encode()
        (out / (p.stem + ".tls")).write_bytes(struct.pack("!I", len(b)) + b + data)
    print(f"{a.frames}: frames {len(fr)}, K = {len(h['tiles'])}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("test")
    b.add_argument("--frames", required=True)
    b.add_argument("--n", type=int, default=20)
    b = sp.add_parser("time")
    b.add_argument("--frames", required=True)
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--methods", default="r1,r4,r8,b1,b2,b4")
    b.add_argument("--pause", type=float, default=0.05)
    b.add_argument("--out", default=None)
    b = sp.add_parser("prep")
    b.add_argument("--frames", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(test=run_test, time=run_time, prep=run_prep)[a.cmd](a)
