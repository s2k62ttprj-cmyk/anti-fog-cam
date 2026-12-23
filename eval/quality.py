"""Image quality. python quality.py pairs GT_DIR LIST tag=DIR ...   -> PSNR / SSIM against the clear photo
                 python quality.py niqe LIST tag=DIR ...            -> no-reference NIQE (lower is better)"""
import os, sys, json, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
def psnr_ssim(a):
    from skimage.metrics import structural_similarity as S
    g, p = (cv2.imread(x) for x in a); 
    if g.shape != p.shape: g = g[(g.shape[0]-p.shape[0])//2:, (g.shape[1]-p.shape[1])//2:][:p.shape[0], :p.shape[1]]
    e = np.mean((g.astype(float) - p) ** 2); return 10 * np.log10(65025 / max(e, 1e-9)), S(g, p, channel_axis=2)
if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]; gt = args.pop(0) if mode == "pairs" else None; files = open(args.pop(0)).read().split("\n"); files = [f for f in files if f]; out = {}
    stem = lambda p: os.path.basename(p).rsplit(".", 1)[0]
    sets = {"hazy input": {f: f for f in files}}; sets.update({k: {f: f"{d}/{stem(f)}.png" for f in files} for k, d in (a.split("=") for a in args)})
    if mode == "pairs":
        with ProcessPoolExecutor(4) as ex:
            for k, m in sets.items(): r = np.array(list(ex.map(psnr_ssim, [(f"{gt}/{stem(f).split('_')[0]}.png", m[f]) for f in files]))); out[k] = dict(psnr=r[:, 0].mean(), ssim=r[:, 1].mean())
    else:
        import torch, pyiqa; torch.set_num_threads(3); n = pyiqa.create_metric("niqe", device="cpu")
        for k, m in sets.items():
            v = []
            for f in files: i = cv2.imread(m[f]); s = 640 / max(i.shape[:2]); i = cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); v.append(float(n(torch.from_numpy(i[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255)))
            out[k] = dict(niqe=float(np.mean(v)))
    for k, v in out.items(): print(f"{k:16}", {a: round(float(b), 3) for a, b in v.items()})
    print("images", len(files))
