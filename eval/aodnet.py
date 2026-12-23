"""AOD-Net (Li et al. 2017) with the MIT-licensed PyTorch weights from MayankSingal/PyTorch-Image-Dehazing.
python aodnet.py LIST OUTDIR dehazer.pth"""
import sys, os, cv2, torch, time, numpy as np
from torch.nn.functional import conv2d, relu
torch.set_flush_denormal(True)  # these weights contain 1e-42 values that make CPUs crawl
torch.set_num_threads(1); w = torch.load(sys.argv[3], map_location="cpu", weights_only=True); os.makedirs(sys.argv[2], exist_ok=True); T = []
C = lambda i, x, p: relu(conv2d(x, w[f"e_conv{i}.weight"], w[f"e_conv{i}.bias"], padding=p))
print("parameters", sum(v.numel() for v in w.values()))
for p in open(sys.argv[1]).read().split("\n"):
    if not p: continue
    x = torch.from_numpy(cv2.imread(p)[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255; t = time.perf_counter()
    a = C(1, x, 0); b = C(2, a, 1); c = C(3, torch.cat((a, b), 1), 2); d = C(4, torch.cat((b, c), 1), 3); k = C(5, torch.cat((a, b, c, d), 1), 1)
    y = relu(k * x - k + 1).clamp(0, 1); T.append((time.perf_counter() - t) / x[0, 0].numel() * 921600)
    cv2.imwrite(f"{sys.argv[2]}/{os.path.basename(p).rsplit('.', 1)[0]}.png", (y[0].permute(1, 2, 0).numpy()[:, :, ::-1] * 255).round().astype(np.uint8))
print("ms per 1280x720, 1 CPU thread", round(float(np.median(T)) * 1000))
