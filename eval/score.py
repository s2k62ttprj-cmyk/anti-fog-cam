"""Score detection files. mAP from pycocotools; precision/recall/false positives at a fixed confidence.

python score.py --data D --out O [--conf 0.35] [--boot 200]"""
import argparse, contextlib, glob, io, json, os, numpy as np, datasets
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def iou(a, b):
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    i = iw * ih; A = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return i / (A(a)[:, None] + A(b)[None] - i + 1e-9)

def to_eval(dets, cats):
    r = [[*d[:5], datasets.COCO80_TO_EVAL[int(d[5])]] for d in dets if int(d[5]) in datasets.COCO80_TO_EVAL]
    return [d for d in r if d[5] in cats]

def coco_map(items, det, cats):
    imgs, ann, dt = [], [], []
    for i, (p, g) in enumerate(items):
        imgs.append({"id": i})
        for c, x, y, w, h in g:
            if c in cats: ann.append({"id": len(ann) + 1, "image_id": i, "category_id": c, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        for x1, y1, x2, y2, s, c in to_eval(det[os.path.basename(p)], cats):
            dt.append({"image_id": i, "category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = {"images": imgs, "annotations": ann, "categories": [{"id": c} for c in cats]}; G.createIndex()
        E = COCOeval(G, G.loadRes(dt), "bbox"); E.evaluate(); E.accumulate(); E.summarize()
    P = E.eval["precision"][0, :, :, 0, 2]; ap = {datasets.CLASSES[c]: float(P[:, k][P[:, k] > -1].mean()) if (P[:, k] > -1).any() else None for k, c in enumerate(cats)}
    return E.stats[0], E.stats[1], ap

def counts(items, det, cats, conf):
    """Per image (tp, fp, gt) at IoU 0.5, greedy by score, class-aware."""
    out = []
    for p, g in items:
        d = sorted([x for x in to_eval(det[os.path.basename(p)], cats) if x[4] >= conf], key=lambda x: -x[4]); tp = 0
        G = np.array([[x, y, x + w, y + h, c] for c, x, y, w, h in g if c in cats], float).reshape(-1, 5); used = np.zeros(len(G), bool)
        if len(G) and d:
            D = np.array(d); I = iou(D[:, :4], G[:, :4]); I[D[:, 5][:, None] != G[None, :, 4]] = 0
            for r in I:
                r = np.where(used, 0, r); j = r.argmax()
                if r[j] >= .5: used[j] = True; tp += 1
        out.append((tp, len(d) - tp, len(G)))
    return np.array(out)

def prf(c):
    tp, fp, n = c.sum(0); p = tp / max(tp + fp, 1); r = tp / max(n, 1); return p, r, 2 * p * r / max(p + r, 1e-9), fp / len(c)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--out"); a.add_argument("--conf", type=float, default=.35); a.add_argument("--glob", default="*"); a.add_argument("--json"); a = a.parse_args(); rows = []
    print(f"{'dataset':14}{'model':13}{'input':16}{'mAP':>6}{'mAP50':>7}{'prec':>7}{'recall':>7}{'F1':>7}{'FP/img':>7}{'ms':>6}")
    for f in sorted(glob.glob(f"{a.out}/{a.glob}.json")):
        j = json.load(open(f)); items, cats = datasets.load(j["dataset"], a.data); m, m50, ap = coco_map(items, j["det"], cats); p, r, f1, fp = prf(counts(items, j["det"], cats, a.conf))
        print(f"{j['dataset']:14}{j['model']:13}{j['tag']:16}{m:6.3f}{m50:7.3f}{p:7.3f}{r:7.3f}{f1:7.3f}{fp:7.2f}{j['ms']:6.0f}")
        rows.append(dict(dataset=j["dataset"], model=j["model"], input=j["tag"], images=len(items), mAP=m, mAP50=m50, AP50=ap, precision=p, recall=r, f1=f1, fp_per_image=fp, ms=j["ms"]))
    if a.json: json.dump(rows, open(a.json, "w"), indent=1)
