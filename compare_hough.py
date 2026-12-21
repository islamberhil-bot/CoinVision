import cv2
import numpy as np
import pandas as pd
import json

from pathlib import Path
from itertools import product
from train import resize_image, read_annotations, iou

dataset = []

for path in sorted(Path("data/val").glob("*.jpg")):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )

    image = resize_image(image)
    h,w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(9,9),2)

    boxes = read_annotations(
        path.with_suffix(".xml"),w,h
    )

    dataset.append((blur,boxes))


results = []

configs = list(product(
    [40,60,80,100],
    [100,150],
    [40,50,60],
    [20,30]
))

for index,(dist,p1,p2,rmin) in enumerate(configs,1):

    tp = fp = fn = 0
    errors = []

    for blur,boxes in dataset:

        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=dist,
            param1=p1,
            param2=p2,
            minRadius=rmin,
            maxRadius=250
        )

        predictions = []

        if circles is not None:
            for x,y,r in circles[0]:
                predictions.append(
                    (x-r,y-r,x+r,y+r)
                )

        matches = []

        for pi,pred in enumerate(predictions):
            for bi,box in enumerate(boxes):

                score = iou(pred,box)

                if score >= 0.5:
                    matches.append((score,pi,bi))

        used_p,used_b = set(),set()

        for score,pi,bi in sorted(matches,reverse=True):

            if pi not in used_p and bi not in used_b:
                used_p.add(pi)
                used_b.add(bi)

        tp += len(used_b)
        fp += len(predictions)-len(used_b)
        fn += len(boxes)-len(used_b)

        errors.append(
            abs(len(predictions)-len(boxes))
        )

    precision = tp/max(tp+fp,1)
    recall = tp/max(tp+fn,1)

    f1 = 2*precision*recall/max(
        precision+recall,1e-10
    )

    results.append({
        "minDist":dist,
        "param1":p1,
        "param2":p2,
        "minRadius":rmin,
        "precision":precision,
        "recall":recall,
        "f1":f1,
        "mae":np.mean(errors)
    })

    print(
        f"[{index}/{len(configs)}] "
        f"F1={f1:.4f} "
        f"MAE={np.mean(errors):.2f}"
    )

df = pd.DataFrame(results).sort_values(
    ["f1","mae"],ascending=[False,True]
)

df.to_csv(
    "results/hough_grid_search.csv",index=False
)

print("\n=== TOP 5 HOUGH CONFIGURATIONS ===")
print(df.head().to_string(index=False))

best = df.iloc[0]

model = {
    "dp":1.2,
    "minDist":int(best["minDist"]),
    "param1":int(best["param1"]),
    "param2":int(best["param2"]),
    "minRadius":int(best["minRadius"]),
    "maxRadius":250
}

with open("models/hough_model.json","w") as f:
    json.dump(model,f,indent=4)

print("\n=== BEST HOUGH MODEL ===")
print(json.dumps(model,indent=4))
print("Best F1:",round(best["f1"],4))
print("Best MAE:",round(best["mae"],4))

