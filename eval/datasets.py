"""Ground truth loaders. All map to one label space: person, bicycle, car, motorcycle, bus, truck."""
import glob, json, os
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
COCO80_TO_EVAL = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}

def rtts(root):
    """RESIDE RTTS. No truck label exists, so truck is not scored on it."""
    m = {"person": 0, "bicycle": 1, "car": 2, "motorbike": 3, "bus": 4}; out = {}
    for f in ("test", "trainval"):
        d = json.load(open(f"{root}/rtts_instances_{f}2017.json")); c = {x["id"]: m[x["name"]] for x in d["categories"]}
        n = {i["id"]: i["file_name"] for i in d["images"]}
        for a in d["annotations"]: out.setdefault(n[a["image_id"]], []).append((c[a["category_id"]], *a["bbox"]))
    r = [(p, out.get(os.path.basename(p), [])) for p in sorted(glob.glob(f"{root}/rtts/img/*.png"))]
    return r, [0, 1, 2, 3, 4]

def foggy_driving(root):
    """Riders count as people. 'train' is not scored."""
    m = {0: 2, 1: 0, 2: 1, 3: 4, 4: 5, 6: 3, 7: 0}; r = []
    for p in sorted(glob.glob(f"{root}/fd/Foggy_Driving/leftImg8bit/*/*/*.png")):
        t = p.replace("leftImg8bit/", "bboxGt/").replace("_leftImg8bit.png", ".txt"); g = []
        for l in open(t):
            v = l.split()
            if len(v) == 5 and int(v[0]) in m:
                c, a, b, x, y = map(int, v); g.append((m[c], a, b, x - a, y - b))
        r.append((p, g))
    return r, [0, 1, 2, 3, 4, 5]

def dawn(root, kind):
    import cv2
    m = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 8: 5}; r = []
    for p in sorted(glob.glob(f"{root}/dawn/{kind}/*.jpg")):
        t = f"{root}/dawn/{kind}/{kind}_YOLO_darknet/{os.path.basename(p)[:-4]}.txt"
        if not os.path.exists(t): continue
        h, w = cv2.imread(p).shape[:2]; g = []
        for l in open(t):
            v = l.split()
            if len(v) == 5 and int(v[0]) in m:
                x, y, bw, bh = [float(a) for a in v[1:]]; g.append((m[int(v[0])], (x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h))
        r.append((p, g))
    return r, [0, 1, 2, 3, 4, 5]

def coco_road(root):
    """COCO val2017 photos with a road vehicle: ordinary weather, to check that enhancement does no harm. Crowd boxes excluded."""
    m = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 8: 5}; d = json.load(open(f"{root}/coco/instances_val2017.json")); out, bad = {}, set()
    for a in d["annotations"]:
        if a["category_id"] in m:
            if a["iscrowd"]: bad.add(a["image_id"])
            out.setdefault(a["image_id"], []).append((m[a["category_id"]], *a["bbox"]))
    r = []
    for i in sorted(d["images"], key=lambda i: i["id"]):
        g, p = out.get(i["id"], []), f"{root}/coco/img/{i['file_name']}"
        if i["id"] not in bad and any(x[0] for x in g) and os.path.exists(p): r.append((p, g))
    return r, [0, 1, 2, 3, 4, 5]

def load(name, root):
    return {"rtts": lambda: rtts(root), "foggy_driving": lambda: foggy_driving(root),
            "dawn_fog": lambda: dawn(root, "Fog"), "dawn_rain": lambda: dawn(root, "Rain"), "coco_road": lambda: coco_road(root)}[name]()
