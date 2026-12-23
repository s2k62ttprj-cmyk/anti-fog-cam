"""python run_det.py MODEL DATASET --data D --models M --out O [--images DIR]
--images: read same-named frames from DIR (e.g. enhanced ones) instead of the originals."""
import argparse, json, os, time, cv2, numpy as np, datasets, detectors
a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("dataset"); a.add_argument("--data"); a.add_argument("--models"); a.add_argument("--out"); a.add_argument("--images"); a.add_argument("--tag", default="original")
a = a.parse_args(); cv2.setNumThreads(1)
items, _ = datasets.load(a.dataset, a.data); d = detectors.load(a.model, a.models); res = {}; T = []
for p, _ in items:
    b = os.path.basename(p); img = cv2.imread(p)
    if a.images:
        e = cv2.imread(f"{a.images}/{os.path.splitext(b)[0]}.png"); assert e is not None, b
        if e.shape != img.shape: e = cv2.resize(e, img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        img = e
    t = time.perf_counter(); r = d.detect(img); T.append(time.perf_counter() - t); res[b] = np.round(r, 4).tolist()
os.makedirs(a.out, exist_ok=True)
json.dump({"model": a.model, "dataset": a.dataset, "tag": a.tag, "ms": float(np.median(T) * 1000), "det": res}, open(f"{a.out}/{a.dataset}__{a.model}__{a.tag}.json", "w"))
print(a.model, a.dataset, a.tag, f"{np.median(T)*1000:.0f} ms")
