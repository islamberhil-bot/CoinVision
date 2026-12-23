import cv2
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from robustness_test import predict
from coin_classifier import validate_boxes
from train import read_annotations
from hybrid import evaluate_boxes

model = joblib.load(
    "models/coin_classifier.joblib"
)

output_dir = Path("results/svm_test")
output_dir.mkdir(parents=True, exist_ok=True)

rows = []

paths = sorted(Path("data/test").glob("*.jpg"))

if not paths:
    raise RuntimeError("Test dataset missing")

for path in paths:

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR |
        cv2.IMREAD_IGNORE_ORIENTATION
    )

    if image is None:
        raise RuntimeError(f"Unreadable: {path}")

    resized, predictions = predict(image)

    h,w = resized.shape[:2]

    gt = read_annotations(
        path.with_suffix(".xml"),w,h
    )

    baseline = predictions["Hybrid Optimized"]

    accepted,rejected = validate_boxes(
        resized,baseline,model
    )

    methods = {
        **predictions,
        "Hybrid SVM":accepted
    }

    for name,boxes in methods.items():

        tp,fp,fn,error,scores = evaluate_boxes(
            boxes,gt
        )

        rows.append({
            "Image":path.name,
            "Method":name,
            "Actual":len(gt),
            "Predicted":len(boxes),
            "TP":tp,
            "FP":fp,
            "FN":fn,
            "Count_error":error,
            "IoU_sum":sum(scores)
        })

    output = resized.copy()

    for box in rejected:

        x1,y1,x2,y2 = map(int,box)

        cv2.rectangle(
            output,(x1,y1),(x2,y2),
            (0,0,255),2
        )

    for i,box in enumerate(accepted,1):

        x1,y1,x2,y2 = map(int,box)

        cv2.rectangle(
            output,(x1,y1),(x2,y2),
            (0,255,0),2
        )

        cv2.putText(
            output,f"#{i}",
            (max(0,x1),max(20,y1-5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,(0,255,0),2
        )

    cv2.imwrite(
        str(output_dir / path.name),
        output
    )

    print(
        f"{path.name}: "
        f"Actual={len(gt)} | "
        f"Before={len(baseline)} | "
        f"SVM={len(accepted)} | "
        f"Rejected={len(rejected)}"
    )

df = pd.DataFrame(rows)

df.to_csv(
    "results/svm_test_details.csv",
    index=False
)

summary = []

for name,group in df.groupby("Method"):

    tp = group["TP"].sum()
    fp = group["FP"].sum()
    fn = group["FN"].sum()

    precision = tp/max(tp+fp,1)
    recall = tp/max(tp+fn,1)

    f1 = (
        2*precision*recall /
        max(precision+recall,1e-10)
    )

    summary.append({
        "Method":name,
        "TP":tp,
        "FP":fp,
        "FN":fn,
        "Precision":precision,
        "Recall":recall,
        "F1":f1,
        "MAE":group["Count_error"].mean(),
        "IoU":group["IoU_sum"].sum()/max(tp,1)
    })

summary = pd.DataFrame(summary).sort_values(
    "F1",ascending=False
)

summary.to_csv(
    "results/svm_test_comparison.csv",
    index=False
)

print("\n=== FINAL TEST COMPARISON ===")
print(summary.to_string(index=False))

print("\nEvaluation complete.")
