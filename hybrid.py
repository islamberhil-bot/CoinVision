import cv2
import json
import numpy as np
import pandas as pd

from pathlib import Path
from train import resize_image, read_annotations, iou
from evaluate import detect

with open("models/hough_model.json") as f:
    hough_model = json.load(f)


def detect_hough(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9,9), 2)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        **hough_model
    )

    boxes = []

    if circles is not None:
        for x,y,r in circles[0]:
            boxes.append((
                float(x-r), float(y-r),
                float(x+r), float(y+r)
            ))

    return boxes


def fuse_boxes(watershed, hough, threshold=0.4):

    result = list(hough)

    for box in watershed:

        if not any(
            iou(box, existing) >= threshold
            for existing in result
        ):
            result.append(box)

    return result


def consensus_boxes(watershed, hough, threshold=0.4):

    return [
        box for box in hough
        if any(
            iou(box, other) >= threshold
            for other in watershed
        )
    ]


def evaluate_boxes(predictions, ground_truth):

    matches = []

    for pi,pred in enumerate(predictions):
        for gi,gt in enumerate(ground_truth):

            score = iou(pred,gt)

            if score >= 0.5:
                matches.append((score,pi,gi))

    used_p,used_g = set(),set()
    scores = []

    for score,pi,gi in sorted(matches,reverse=True):

        if pi not in used_p and gi not in used_g:

            used_p.add(pi)
            used_g.add(gi)
            scores.append(score)

    tp = len(used_g)
    fp = len(predictions)-tp
    fn = len(ground_truth)-tp

    error = abs(
        len(predictions)-len(ground_truth)
    )

    return tp,fp,fn,error,scores


def compare():

    names = [
        "Watershed",
        "Hough",
        "Hybrid_Union_03",
        "Hybrid_Union_04",
        "Hybrid_Union_05",
        "Hybrid_Consensus"
    ]

    stats = {
        name: {
            "tp":0, "fp":0, "fn":0,
            "errors":[], "ious":[]
        }
        for name in names
    }

    paths = sorted(Path("data/val").glob("*.jpg"))

    for path in paths:

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR |
            cv2.IMREAD_IGNORE_ORIENTATION
        )

        image, features = detect(image)

        h,w = image.shape[:2]

        gt = read_annotations(
            path.with_suffix(".xml"),w,h
        )

        watershed = []

        for f in features:
            x,y,bw,bh = f["bbox"]
            watershed.append((x,y,x+bw,y+bh))

        hough = detect_hough(image)

        predictions = {
            "Watershed": watershed,
            "Hough": hough,
            "Hybrid_Union_03":
                fuse_boxes(watershed,hough,0.3),
            "Hybrid_Union_04":
                fuse_boxes(watershed,hough,0.4),
            "Hybrid_Union_05":
                fuse_boxes(watershed,hough,0.5),
            "Hybrid_Consensus":
                consensus_boxes(watershed,hough)
        }

        for name,boxes in predictions.items():

            tp,fp,fn,error,scores = evaluate_boxes(
                boxes,gt
            )

            stats[name]["tp"] += tp
            stats[name]["fp"] += fp
            stats[name]["fn"] += fn
            stats[name]["errors"].append(error)
            stats[name]["ious"].extend(scores)

        print(
            f"{path.name}: Actual={len(gt)} "
            f"Watershed={len(watershed)} "
            f"Hough={len(hough)}"
        )

    rows = []

    for name,s in stats.items():

        tp,fp,fn = s["tp"],s["fp"],s["fn"]

        precision = tp/max(tp+fp,1)
        recall = tp/max(tp+fn,1)

        f1 = 2*precision*recall/max(
            precision+recall,1e-10
        )

        rows.append({
            "Method":name,
            "TP":tp,
            "FP":fp,
            "FN":fn,
            "Precision":precision,
            "Recall":recall,
            "F1":f1,
            "MAE":np.mean(s["errors"]),
            "IoU":np.mean(s["ious"]) if s["ious"] else 0
        })

    df = pd.DataFrame(rows).sort_values(
        ["F1","MAE"],ascending=[False,True]
    )

    df.to_csv(
        "results/methods_comparison.csv",
        index=False
    )

    print("\n=== FINAL METHODS COMPARISON ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    compare()


def intersection_over_min(a,b):

    x1 = max(a[0],b[0])
    y1 = max(a[1],b[1])
    x2 = min(a[2],b[2])
    y2 = min(a[3],b[3])

    inter = max(0,x2-x1)*max(0,y2-y1)

    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])

    return inter/max(min(area_a,area_b),1)


def clean_boxes(boxes, ratio=0.65,
                min_relative=0.25, iom=0.85):

    if not boxes:
        return []

    candidates = []

    for b in boxes:

        w = b[2]-b[0]
        h = b[3]-b[1]

        if w <= 0 or h <= 0:
            continue

        if min(w,h)/max(w,h) >= ratio:
            candidates.append(b)

    if not candidates:
        return []

    def area(b):
        return (b[2]-b[0])*(b[3]-b[1])

    median_area = np.median([
        area(b) for b in candidates
    ])

    candidates = [
        b for b in candidates
        if area(b) >= median_area*min_relative
    ]

    candidates.sort(key=area,reverse=True)

    result = []

    for b in candidates:

        if not any(
            intersection_over_min(b,r) >= iom
            for r in result
        ):
            result.append(b)

    return result


def optimize_cleanup():

    from itertools import product

    dataset = []

    for path in sorted(Path("data/val").glob("*.jpg")):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR |
            cv2.IMREAD_IGNORE_ORIENTATION
        )

        image,features = detect(image)
        h,w = image.shape[:2]

        gt = read_annotations(
            path.with_suffix(".xml"),w,h
        )

        wb = []

        for f in features:
            x,y,bw,bh = f["bbox"]
            wb.append((x,y,x+bw,y+bh))

        hb = detect_hough(image)

        boxes = fuse_boxes(wb,hb,0.3)

        dataset.append((boxes,gt))

    results = []

    for ratio,relative,iom in product(
        [0,0.50,0.65,0.75,0.85],
        [0,0.10,0.20,0.30,0.40],
        [0.70,0.85,0.95,1.01]
    ):

        tp = fp = fn = 0
        errors = []

        for boxes,gt in dataset:

            cleaned = clean_boxes(
                boxes,ratio,relative,iom
            )

            t,p,n,e,_ = evaluate_boxes(
                cleaned,gt
            )

            tp += t
            fp += p
            fn += n
            errors.append(e)

        precision = tp/max(tp+fp,1)
        recall = tp/max(tp+fn,1)

        f1 = 2*precision*recall/max(
            precision+recall,1e-10
        )

        results.append({
            "ratio":ratio,
            "min_relative":relative,
            "iom":iom,
            "TP":tp,
            "FP":fp,
            "FN":fn,
            "precision":precision,
            "recall":recall,
            "f1":f1,
            "mae":np.mean(errors)
        })

    df = pd.DataFrame(results).sort_values(
        ["f1","mae"],ascending=[False,True]
    )

    df.to_csv(
        "results/cleanup_optimization.csv",
        index=False
    )

    print("\n=== CLEANUP TOP 5 ===")
    print(df.head().to_string(index=False))

    best = df.iloc[0]

    params = {
        "ratio":float(best["ratio"]),
        "min_relative":float(best["min_relative"]),
        "iom":float(best["iom"])
    }

    with open("models/cleanup_model.json","w") as f:
        json.dump(params,f,indent=4)

    print("\n=== BEST CLEANUP ===")
    print(json.dumps(params,indent=4))
    print("Best F1:",round(best["f1"],4))
    print("Best MAE:",round(best["mae"],4))

