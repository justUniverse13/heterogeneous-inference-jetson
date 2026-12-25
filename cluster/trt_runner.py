import ctypes
import glob
import time
import cv2
import numpy as np
import tensorrt as trt

_H2D, _D2H = (1, 2)

def _load_cudart():
    names = (["libcudart.so"] +
             sorted(glob.glob("/usr/local/cuda/lib64/libcudart.so*"), reverse=True) +
             sorted(glob.glob("/usr/lib/aarch64-linux-gnu/libcudart.so*"), reverse=True))
    for n in names:
        try:
            return ctypes.CDLL(n)
        except OSError:
            continue
    raise OSError("libcudart not found")

_rt = _load_cudart()
_rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
_rt.cudaMemcpyAsync.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
]
_rt.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
_rt.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
_rt.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]

def _pinned_empty(shape, dtype):
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    ptr = ctypes.c_void_p()
    if _rt.cudaHostAlloc(ctypes.byref(ptr), nbytes, 0) != 0:
        return (np.empty(shape, dtype=dtype), False)
    buf = (ctypes.c_byte * nbytes).from_address(ptr.value)
    return (np.frombuffer(buf, dtype=dtype).reshape(shape), True)

def _ck(err, what):
    if err != 0:
        raise RuntimeError(f"CUDA error {err} in {what}")

class TRTDetector:
    def __init__(self, engine_path, conf=0.25, iou=0.45, classes=(0, )):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"cannot load {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = ctypes.c_void_p()
        _ck(_rt.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")
        self.inp = self.out = None
        self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host, self.pinned = _pinned_empty(shape, dtype)
            dev = ctypes.c_void_p()
            _ck(_rt.cudaMalloc(ctypes.byref(dev), host.nbytes), "cudaMalloc")
            self.ctx.set_tensor_address(name, dev.value)
            self.bufs[name] = (host, dev)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = name
            else:
                self.out = name
        self.imgsz = self.bufs[self.inp][0].shape[2]
        self.conf, self.iou, self.classes = (conf, iou, list(classes))

    def preprocess(self, img):
        h, w = img.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = (int(round(h * s)), int(round(w * s)))
        top, left = ((self.imgsz - nh) // 2, (self.imgsz - nw) // 2)
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.copyMakeBorder(r, top, self.imgsz - nh - top, left, self.imgsz - nw - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, swapRB=True)
        dt = self.bufs[self.inp][0].dtype
        return (x if x.dtype == dt else x.astype(dt), s, left, top)

    def infer_raw(self, x):
        host_in, dev_in = self.bufs[self.inp]
        host_out, dev_out = self.bufs[self.out]
        np.copyto(host_in, x)
        _ck(_rt.cudaMemcpyAsync(dev_in, host_in.ctypes.data, host_in.nbytes, _H2D, self.stream),
            "H2D")
        if not self.ctx.execute_async_v3(self.stream.value):
            raise RuntimeError("execute_async_v3 returned False")
        _ck(
            _rt.cudaMemcpyAsync(host_out.ctypes.data, dev_out, host_out.nbytes, _D2H,
                                self.stream), "D2H")
        _ck(_rt.cudaStreamSynchronize(self.stream), "sync")
        return host_out

    def postprocess(self, out):
        p = out[0]
        if self.classes == [0]:
            conf = p[4].astype(np.float32)
            keep = conf >= self.conf
            if not keep.any():
                return np.zeros((0, 6), np.float32)
            c = conf[keep]
            k = np.zeros_like(c)
        else:
            scores = p[4:].astype(np.float32)
            cls = scores.argmax(0)
            conf = scores.max(0)
            keep = conf >= self.conf
            if self.classes:
                keep &= np.isin(cls, self.classes)
            if not keep.any():
                return np.zeros((0, 6), np.float32)
            c, k = (conf[keep], cls[keep].astype(np.float32))
        b = p[:4, keep].T.astype(np.float32)
        xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], 1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), c.tolist(), self.conf, self.iou)
        idx = np.array(idx, dtype=int).reshape(-1)
        return np.concatenate([xywh[idx], c[idx, None], k[idx, None]], 1)

    def detect(self, img):
        x, *_ = self.preprocess(img)
        return self.postprocess(self.infer_raw(x))

    def max_conf(self, img):
        x, *_ = self.preprocess(img)
        out = self.infer_raw(x)[0]
        return float(out[4 + self.classes[0]].max()) if self.classes else float(out[4:].max())

if __name__ == "__main__":
    import sys

    det = TRTDetector(sys.argv[1], classes=(0, ))
    img = cv2.imread(sys.argv[2]) if len(sys.argv) > 2 else np.zeros((1080, 1920, 3), np.uint8)
    for _ in range(30):
        det.detect(img)
    tp, ti, tq, tt = ([], [], [], [])
    for _ in range(200):
        t0 = time.perf_counter()
        x, *_ = det.preprocess(img)
        t1 = time.perf_counter()
        out = det.infer_raw(x)
        t2 = time.perf_counter()
        d = det.postprocess(out)
        t3 = time.perf_counter()
        tp.append((t1 - t0) * 1000.0)
        ti.append((t2 - t1) * 1000.0)
        tq.append((t3 - t2) * 1000.0)
        tt.append((t3 - t0) * 1000.0)
    med = lambda a: float(np.median(a))
    print(f"imgsz={det.imgsz} detections={len(d)} total_median={med(tt):.2f} ms"
          f" p95={np.percentile(tt, 95):.2f} ms (pre {med(tp):.2f}, infer {med(ti):.2f}, post"
          f" {med(tq):.2f})")
