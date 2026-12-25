import sys, json, io, contextlib
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SEQ = {"nx2": "MOT20-01", "nx3": "MOT20-02", "nx4": "MOT20-03", "nano1": "MOT20-05"}
f, ann = sys.argv[1:3]
q = contextlib.redirect_stdout(io.StringIO())
with q:
    gt = COCO(ann)
cat = gt.getCatIds()[0]
if f.endswith(".jsonl"):
    ids = {}
    for im in gt.dataset["images"]:
        p = im["file_name"].replace("\\", "/").split("/")
        ids[next((x for x in p if x.startswith("MOT20-"))), p[-1].split(".")[0]] = im["id"]
    seen, dets = (set(), [])
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        i = ids[SEQ[r["src"]], r["file"]]
        seen.add(i)
        dets += [dict(image_id=i, category_id=cat, bbox=d[:4], score=d[4]) for d in r["dets"]]
    print("frames", len(seen), "of", len(ids), "boxes", len(dets))
else:
    dets = json.load(open(f))
with q:
    dt = gt.loadRes(dets)
    e = COCOeval(gt, dt, "bbox")
    e.evaluate()
    e.accumulate()
    e.summarize()
    st = e.stats
    for a in gt.dataset["annotations"]:
        a["area"] = a["bbox"][3]**2
    gt.createIndex()
    dh = gt.loadRes(dets)
    for a in dh.dataset["annotations"]:
        a["area"] = a["bbox"][3]**2
    dh.createIndex()
    eh = COCOeval(gt, dh, "bbox")
    eh.params.areaRng = [[0, 10000000000.0], [0, 64**2], [64**2, 128**2], [128**2, 10000000000.0]]
    eh.params.areaRngLbl = ["all", "small", "medium", "large"]
    eh.evaluate()
    eh.accumulate()
    eh.summarize()
    sh = eh.stats
print(
    json.dumps(
        dict(detections=len(dets), mAP=st[0], mAP50=st[1], AP_h_small=sh[3], AP_h_medium=sh[4],
             AP_h_large=sh[5], AR_h_small=sh[9]), indent=1))
