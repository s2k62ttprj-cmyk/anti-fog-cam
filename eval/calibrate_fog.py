"""Fit the fog score. python calibrate_fog.py features.json DENSE_LIST
Positives: SOTS outdoor hazy, Foggy Driving, DAWN fog. Negatives: SOTS outdoor clear. Split by scene."""
import json, sys, zlib, os, numpy as np, torch
F = json.load(open(sys.argv[1])); K = ["dark", "contrast", "saturation", "p5"]
dense = {os.path.basename(l.strip()) for l in open(sys.argv[2])}
def src(p): return "clear" if "/gt/" in p else "sots" if "/hazy/" in p else "fd" if "Foggy_Driving" in p else "dawn" if "/Fog/" in p else "rain"
P = [p for p in F]; S = np.array([src(p) for p in P]); X = np.array([[F[p][k] for k in K] for p in P], np.float32)
scene = [os.path.basename(p).split("_")[0].split(".")[0] if "/SOTS/" in p else p for p in P]
test = np.array([zlib.crc32(s.encode()) % 2 == 0 for s in scene]); use = S != "rain"; y = (S != "clear").astype(np.float32)
wt = np.where(S == "clear", 1.0, np.where(S == "sots", .5, 1.0)).astype(np.float32)
tr = torch.tensor(np.flatnonzero(~test & use)); Xt, yt, w = map(torch.tensor, (X, y, wt)); b = torch.zeros(5, requires_grad=True)
o = torch.optim.LBFGS([b], max_iter=300)
def f():
    o.zero_grad(); z = Xt[tr] @ b[1:] + b[0]; l = (torch.nn.functional.binary_cross_entropy_with_logits(z, yt[tr], reduction="none") * w[tr]).mean() + .002 * (b[1:] ** 2).sum(); l.backward(); return l
o.step(f); b = b.detach().numpy(); s = 1 / (1 + np.exp(-(X @ b[1:] + b[0])))
def auc(p, n): return float((p[:, None] > n[None]).mean())
T = test & use; print("weights", dict(bias=round(float(b[0]), 2), **{k: round(float(v), 2) for k, v in zip(K, b[1:])}))
print("held-out AUC", {k: round(auc(s[T & (S == k)], s[T & (S == "clear")]), 3) for k in ("sots", "fd", "dawn")})
for k in ("clear", "sots", "fd", "dawn", "rain"): print(k, "p10/50/90", np.percentile(s[(S == k)], [10, 50, 90]).round(2))
d = np.array([os.path.basename(p) in dense for p in P]); print("Foggy Driving dense median", np.median(s[d]).round(2), "other", np.median(s[(S == "fd") & ~d]).round(2))
