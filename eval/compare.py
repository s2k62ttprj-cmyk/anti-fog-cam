"""Does an enhanced input beat the original? Paired bootstrap over images, plus dense-fog and dark subsets.

python compare.py --data D --out O [--conf 0.35] [--boot 2000] [--json F]
An enhanced input only "helps" if the 95% interval of its F1 change is wholly above zero."""
import argparse, collections, glob, json, os, cv2, numpy as np, datasets
from score import counts, coco_map

a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--out"); a.add_argument("--conf", type=float, default=.35); a.add_argument("--boot", type=int, default=2000); a.add_argument("--json"); a = a.parse_args()
rng = np.random.default_rng(1); T = ["original", "B_auto", "B_50", "C_auto", "C_50", "AODNet"]
runs = collections.defaultdict(dict); sets = {}
for f in sorted(glob.glob(f"{a.out}/*.json")):
    j = json.load(open(f)); sets.setdefault(j["dataset"], datasets.load(j["dataset"], a.data)); runs[j["model"]][j["dataset"], j["tag"]] = j["det"]
dark = {d: np.array([cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_8).mean() < 80 for p, _ in it]) for d, (it, _) in sets.items()}
dense = {os.path.basename(l.strip()) for f in glob.glob(f"{a.data}/**/*testdense_filenames.txt", recursive=True) for l in open(f)}
isdense = {d: np.array([any(os.path.basename(p).split("_leftImg8bit")[0] in x for x in dense) for p, _ in it]) if d == "foggy_driving" else np.zeros(len(it), bool) for d, (it, _) in sets.items()}
f1 = lambda c: 2 * c[..., 0] / np.maximum(c[..., 0] * 2 + c[..., 1] + (c[..., 2] - c[..., 0]), 1)
out = []
for m, R in runs.items():
    C = {k: counts(sets[k[0]][0], v, sets[k[0]][1], a.conf) for k, v in R.items()}
    groups = {d: {d: np.ones(len(sets[d][0]), bool)} for d in sets}
    groups["all"] = {d: np.ones(len(sets[d][0]), bool) for d in sets}
    if "foggy_driving" in sets: groups["dense (Foggy Driving)"] = {"foggy_driving": isdense["foggy_driving"]}
    groups["dark (all sets)"] = dark; groups["fog only"] = {d: np.ones(len(sets[d][0]), bool) for d in sets if d != "dawn_rain"}
    has = [t for t in T if all((d, t) in C for d in sets)]
    for g, sel in groups.items():
        cat = lambda t: np.concatenate([C[d, t][s] for d, s in sel.items()]); base = cat("original"); n = len(base)
        if not n: continue
        idx = rng.integers(0, n, (a.boot, n)); print(f"\n{m}  {g}  ({n} images, {base[:,2].sum()} objects)")
        for t in has:
            c = cat(t); s = c.sum(0); dlt = f1(c[idx].sum(1)) - f1(base[idx].sum(1)); lo, hi = np.percentile(dlt, [2.5, 97.5])
            r = dict(model=m, group=g, input=t, images=n, objects=int(s[2]), precision=s[0] / max(s[0] + s[1], 1), recall=s[0] / max(s[2], 1), f1=float(f1(s)), d_f1=float(f1(s) - f1(base.sum(0))), lo=float(lo), hi=float(hi), missed=1 - s[0] / max(s[2], 1), fp_per_image=s[1] / n)
            out.append({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()})
            print(f"  {t:9} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f}  FP/img {r['fp_per_image']:.2f}" + ("" if t == "original" else f"  dF1 {r['d_f1']:+.3f} [{lo:+.3f},{hi:+.3f}]" + ("  helps" if lo > 0 else "  hurts" if hi < 0 else "")))
if a.json: json.dump(out, open(a.json, "w"), indent=1)
