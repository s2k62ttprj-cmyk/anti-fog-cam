"""COCO detectors behind one interface: detect(bgr) -> [n,6] array (x1,y1,x2,y2,score,coco80 class).

Every decoder is written out here so pre/post-processing is comparable between models and
matches what the web app does (src/detect/yolox.ts mirrors the YOLOX branch).
"""
import cv2, numpy as np, onnxruntime as ort

COCO91 = [1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90]
TO80 = {c: i for i, c in enumerate(COCO91)}

def session(path, threads=1):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; o.log_severity_level = 3
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

def letterbox(img, size, pad=114):
    h, w = img.shape[:2]; r = min(size / h, size / w)
    nh, nw = int(h * r), int(w * r)
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
    out = np.full((size, size, 3), pad, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return out, r

def nms(boxes, scores, cls, thr=0.45, keep_top=100):
    if len(boxes) == 0: return np.zeros((0, 6), np.float32)
    off = cls[:, None] * 8192.0; b = boxes + off
    order = scores.argsort()[::-1][:1000]; keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while len(order) and len(keep) < keep_top:
        i = order[0]; keep.append(i); r = order[1:]
        iw = np.clip(np.minimum(b[i, 2], b[r, 2]) - np.maximum(b[i, 0], b[r, 0]), 0, None)
        ih = np.clip(np.minimum(b[i, 3], b[r, 3]) - np.maximum(b[i, 1], b[r, 1]), 0, None)
        inter = iw * ih; order = r[inter / (area[i] + area[r] - inter + 1e-9) <= thr]
    return np.concatenate([boxes[keep], scores[keep, None], cls[keep, None]], 1).astype(np.float32)

class YoloX:
    """YOLOX. rect=False: square letterbox as in the reference demo. rect=True: long side = size,
    short side rounded up to the stride-32 grid (needs unlock_yolox.py); this is what the app does."""
    def __init__(self, path, size=None, threads=1, rect=False):
        self.s = session(path, threads); self.rect = rect; self.size = size or self.s.get_inputs()[0].shape[2]; self.G = {}
    def grid(self, W, H):
        if (W, H) not in self.G:
            g, st = [], []
            for s in (8, 16, 32):
                y, x = np.mgrid[:H // s, :W // s]; g.append(np.stack([x, y], -1).reshape(-1, 2)); st.append(np.full((g[-1].shape[0], 1), s))
            self.G[W, H] = np.concatenate(g), np.concatenate(st)
        return self.G[W, H]
    def detect(self, img, conf=0.01):
        h, w = img.shape[:2]; r = self.size / max(h, w); W = H = self.size
        if self.rect: W, H = (int(np.ceil(v * r / 32 - 1e-6)) * 32 for v in (w, h))
        x = np.full((H, W, 3), 114, np.uint8); nw, nh = min(W, round(w * r)), min(H, round(h * r))
        x[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        o = self.s.run(None, {self.s.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]; g, st = self.grid(W, H)
        s = o[:, 4:5] * o[:, 5:]; c = s.argmax(1); p = s.max(1); m = p > conf
        xy = (o[m, :2] + g[m]) * st[m]; wh = np.exp(o[m, 2:4]) * st[m]
        return nms(np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r, p[m], c[m])

class Detr:
    """D-FINE / RF-DETR HF exports: square stretch, normalised cxcywh, sigmoid logits, no NMS."""
    def __init__(self, path, size, norm=False, coco91=False, threads=1, rect=False):
        self.rect = rect
        self.s = session(path, threads); self.size, self.norm, self.c91 = size, norm, coco91
    def detect(self, img, conf=0.01):
        h, w = img.shape[:2]; sw = sh = self.size
        if self.rect:  # keep aspect ratio, round to the stride-32 grid
            k = self.size / max(h, w); sw, sh = (max(32, round(v * k / 32) * 32) for v in (w, h))
        x = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA if w > sw else cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255
        if self.norm: x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        o = dict(zip([i.name for i in self.s.get_outputs()], self.s.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})))
        p = 1 / (1 + np.exp(-o["logits"][0])); b = o["pred_boxes"][0]
        if self.c91: p = p[:, COCO91]
        q, c = np.where(p > conf); s = p[q, c]; k = s.argsort()[::-1][:100]; q, c, s = q[k], c[k], s[k]
        cx, cy, bw, bh = b[q].T
        return np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, s, c], 1).astype(np.float32)

class NanoDet:
    def __init__(self, path, threads=1): self.s = session(path, threads); self.size = 416
    def detect(self, img, conf=0.01):
        x, r = letterbox(img, 416, 0)
        x = (x.astype(np.float32) - np.float32([103.53, 116.28, 123.675])) / np.float32([57.375, 57.12, 58.395])
        o = [a.reshape(-1, a.shape[-1]) for a in self.s.run(None, {self.s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})]
        P = {a.shape[0]: a for a in o if a.shape[1] == 80}; R = {a.shape[0]: a for a in o if a.shape[1] != 80}
        B, S, C = [], [], []
        for s in (8, 16, 32, 64):
            n = int(np.ceil(416 / s)); p, d = P.get(n * n), R.get(n * n)
            if p is None: continue
            y, X = np.mgrid[:n, :n]; ctr = (np.stack([X, y], -1).reshape(-1, 2) + .5) * s - .5
            d = d.reshape(-1, 4, d.shape[1] // 4); e = np.exp(d - d.max(-1, keepdims=True)); d = (e / e.sum(-1, keepdims=True) @ np.arange(d.shape[-1])) * s
            m = p.max(1) > conf
            B.append(np.concatenate([ctr[m] - d[m, :2], ctr[m] + d[m, 2:]], 1)); S.append(p[m].max(1)); C.append(p[m].argmax(1))
        return nms(np.concatenate(B) / r, np.concatenate(S), np.concatenate(C))

class EffDet0:
    """MediaPipe's EfficientDet-Lite0 TFLite, run with LiteRT."""
    def __init__(self, path, threads=1):
        from ai_edge_litert.interpreter import Interpreter
        self.i = Interpreter(path, num_threads=threads); self.i.allocate_tensors()
        A = []
        for l in range(3, 8):
            s = 2 ** l; n = int(np.ceil(320 / s)); y, x = np.mgrid[:n, :n]; per = []
            for o in range(3):
                for a in (1, 2, .5):
                    k = 3.0 * s * 2 ** (o / 3); per.append((k * a ** .5, k / a ** .5))
            for yy, xx in zip(y.ravel(), x.ravel()):
                A += [((xx + .5) * s, (yy + .5) * s, w, h) for w, h in per]
        self.a = np.array(A, np.float32)
    def detect(self, img, conf=0.01):
        h, w = img.shape[:2]; x = cv2.resize(img, (320, 320))[:, :, ::-1].astype(np.float32)
        self.i.set_tensor(self.i.get_input_details()[0]["index"], ((x - 127) / 128)[None]); self.i.invoke()
        o = [self.i.get_tensor(d["index"])[0] for d in self.i.get_output_details()]
        p = next(a for a in o if a.shape[1] == 90); t = next(a for a in o if a.shape[1] == 4)
        if p.min() < 0 or p.max() > 1: p = 1 / (1 + np.exp(-p))
        p = p[:, [c - 1 for c in COCO91]]; s, c = p.max(1), p.argmax(1); m = s > conf; t, a = t[m], self.a[m]
        cx, cy = t[:, 1] * a[:, 2] + a[:, 0], t[:, 0] * a[:, 3] + a[:, 1]; bw, bh = np.exp(t[:, 3]) * a[:, 2], np.exp(t[:, 2]) * a[:, 3]
        k = np.float32([w, h, w, h]) / 320
        return nms(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) * k, s[m], c[m])

def load(name, d, threads=1):
    if name.startswith("dfine_n_r"): return Detr(f"{d}/dfine_n.onnx", int(name[9:]), threads=threads, rect=True)
    if "_r" in name and name.startswith("yolox"):
        n, r = name.split("_r"); return YoloX(f"{d}/{n}_dyn.onnx", int(r), threads, rect=True)
    return {
        "yolox_nano": lambda: YoloX(f"{d}/yolox_nano.onnx", threads=threads),
        "yolox_tiny": lambda: YoloX(f"{d}/yolox_tiny.onnx", threads=threads),
        "yolox_s": lambda: YoloX(f"{d}/yolox_s.onnx", threads=threads),
        "nanodet": lambda: NanoDet(f"{d}/nanodet.onnx", threads),
        "dfine_n": lambda: Detr(f"{d}/dfine_n.onnx", 640, threads=threads),
        "dfine_n_int8": lambda: Detr(f"{d}/dfine_n_int8.onnx", 640, threads=threads),
        "dfine_n_480": lambda: Detr(f"{d}/dfine_n.onnx", 480, threads=threads),
        "rfdetr_n": lambda: Detr(f"{d}/rfdetr_n.onnx", 384, norm=True, coco91=True, threads=threads),
        "effdet0": lambda: EffDet0(f"{d}/effdet0.tflite", threads),
    }[name]()
