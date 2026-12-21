import cv2
import json
import numpy as np
import pandas as pd

from pathlib import Path
from evaluate import detect
from train import read_annotations
from hybrid import (
    detect_hough,
    fuse_boxes,
    clean_boxes,
    evaluate_boxes
)

with open("models/cleanup_model.json") as f:
    params = json.load(f)

names = [
    "Watershed",
    "Hough",
    "Hybrid",
    "Hybrid Optimized"
]

stats = {
    name: {
        "TP":0, "FP":0, "FN":0,
        "errors":[], "ious":[]
    }
    for name in names
}

for path in sorted(Path("data/test").glob("*.jpg")):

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
    hybrid = fuse_boxes(wb,hb,0.3)
    optimized = clean_boxes(hybrid,**params)

    predictions = {
        "Watershed":wb,
        "Hough":hb,
        "Hybrid":hybrid,
        "Hybrid Optimized":optimized
    }

    for name,boxes in predictions.items():

        tp,fp,fn,error,ious = evaluate_boxes(
            boxes,gt
        )

        stats[name]["TP"] += tp
        stats[name]["FP"] += fp
        stats[name]["FN"] += fn
        stats[name]["errors"].append(error)
        stats[name]["ious"].extend(ious)

    print(
        f"{path.name}: "
        f"Actual={len(gt)} "
        f"Optimized={len(optimized)}"
    )

rows = []

for name,s in stats.items():

    tp,fp,fn = s["TP"],s["FP"],s["FN"]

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
    "F1",ascending=False
)

df.to_csv(
    "results/final_test_comparison.csv",
    index=False
)

print("\n=== FINAL TEST COMPARISON ===")
print(df.to_string(index=False))

