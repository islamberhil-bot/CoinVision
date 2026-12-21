import cv2
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from train import resize_image, read_annotations, segment, iou
from pipeline import extract_features


with open("models/optimized_model.json") as f:
    model = json.load(f)


def detect(image):
    image = resize_image(image)
    h, w = image.shape[:2]

    binary = segment(image)
    features = extract_features(binary)

    valid = [
        f for f in features
        if model["min_normalized_area"]
        <= f["area"] / (h*w)
        <= model["max_normalized_area"]
        and f["circularity"] >= model["min_circularity"]
    ]

    return image, valid


def evaluate(split):
    rows = []
    all_ious = []

    folder = Path("results") / split
    folder.mkdir(parents=True, exist_ok=True)

    images = sorted(Path(f"data/{split}").glob("*.jpg"))

    for path in images:
        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

        image, features = detect(image)
        h, w = image.shape[:2]

        boxes = read_annotations(
            path.with_suffix(".xml"), w, h
        )

        matches = []

        for fi, f in enumerate(features):
            x, y, bw, bh = f["bbox"]

            for bi, box in enumerate(boxes):
                score = iou((x,y,x+bw,y+bh), box)

                if score >= 0.5:
                    matches.append((score, fi, bi))

        used_f, used_b = set(), set()

        for score, fi, bi in sorted(matches, reverse=True):
            if fi not in used_f and bi not in used_b:
                used_f.add(fi)
                used_b.add(bi)
                all_ious.append(score)

        tp = len(used_b)
        fp = len(features) - tp
        fn = len(boxes) - tp

        rows.append({
            "Image": path.name,
            "Actual": len(boxes),
            "Predicted": len(features),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Count_error": abs(len(features)-len(boxes))
        })

        output = image.copy()

        for fi, f in enumerate(features):
            x,y,bw,bh = f["bbox"]

            color = (0,255,0) if fi in used_f else (0,0,255)

            cv2.rectangle(
                output, (x,y), (x+bw,y+bh), color, 2
            )

        for bi, box in enumerate(boxes):
            if bi not in used_b:
                x1,y1,x2,y2 = map(int,box)
                cv2.rectangle(
                    output,(x1,y1),(x2,y2),(255,0,0),2
                )

        cv2.imwrite(str(folder/path.name), output)

        print(
            f"{path.name}: Actual={len(boxes)} "
            f"Predicted={len(features)} "
            f"TP={tp} FP={fp} FN={fn}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(f"results/{split}_metrics.csv", index=False)

    tp = df["TP"].sum()
    fp = df["FP"].sum()
    fn = df["FN"].sum()

    precision = tp / max(tp+fp, 1)
    recall = tp / max(tp+fn, 1)
    f1 = 2*precision*recall / max(precision+recall, 1e-10)

    print(f"\n=== {split.upper()} RESULTS ===")
    print("Images:", len(df))
    print("Actual objects:", df["Actual"].sum())
    print("Predicted objects:", df["Predicted"].sum())
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Mean IoU: {np.mean(all_ious) if all_ious else 0:.4f}")
    print(f"MAE: {df['Count_error'].mean():.4f}")

    plt.figure(figsize=(13,5))
    plt.plot(df["Actual"], "o-", label="Ground Truth")
    plt.plot(df["Predicted"], "s--", label="Prediction")
    plt.xlabel("Image")
    plt.ylabel("Number of coins")
    plt.title(f"CoinVision - {split} evaluation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/{split}_comparison.png")
    plt.close()


if __name__ == "__main__":
    evaluate("test")


def optimize():
    from itertools import product

    print("\n=== GRID SEARCH ===")

    dataset = []

    for path in sorted(Path("data/val").glob("*.jpg")):
        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

        image = resize_image(image)
        h, w = image.shape[:2]

        boxes = read_annotations(
            path.with_suffix(".xml"), w, h
        )

        features = extract_features(segment(image))

        for f in features:
            f["normalized_area"] = f["area"] / (h*w)

        dataset.append((features, boxes))

    min_areas = [0.001, 0.002, 0.003, 0.004, 0.005]
    max_areas = [0.08, 0.12, 0.16, 0.20, 0.25]
    circularities = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

    results = []

    for amin, amax, circ in product(
        min_areas, max_areas, circularities
    ):
        tp = fp = fn = 0
        errors = []

        for features, boxes in dataset:

            valid = [
                f for f in features
                if amin <= f["normalized_area"] <= amax
                and f["circularity"] >= circ
            ]

            matches = []

            for fi, f in enumerate(valid):
                x,y,w,h = f["bbox"]

                for bi, box in enumerate(boxes):
                    score = iou((x,y,x+w,y+h), box)

                    if score >= 0.5:
                        matches.append((score,fi,bi))

            used_f, used_b = set(), set()

            for score,fi,bi in sorted(matches,reverse=True):
                if fi not in used_f and bi not in used_b:
                    used_f.add(fi)
                    used_b.add(bi)

            tp += len(used_b)
            fp += len(valid) - len(used_b)
            fn += len(boxes) - len(used_b)

            errors.append(abs(len(valid)-len(boxes)))

        precision = tp / max(tp+fp,1)
        recall = tp / max(tp+fn,1)

        f1 = 2*precision*recall / max(
            precision+recall, 1e-10
        )

        results.append({
            "min_normalized_area": amin,
            "max_normalized_area": amax,
            "min_circularity": circ,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mae": np.mean(errors)
        })

    df = pd.DataFrame(results).sort_values(
        ["f1","mae"], ascending=[False,True]
    )

    df.to_csv("results/grid_search.csv",index=False)

    best = df.iloc[0]

    print("\nCombinations tested:", len(df))
    print("\n=== TOP 5 CONFIGURATIONS ===")
    print(df.head().to_string(index=False))

    optimized = model.copy()

    for key in [
        "min_normalized_area",
        "max_normalized_area",
        "min_circularity"
    ]:
        optimized[key] = float(best[key])

    with open("models/optimized_model.json","w") as f:
        json.dump(optimized,f,indent=4)

    print("\n=== BEST PARAMETERS ===")
    print(json.dumps(optimized,indent=4))

    print("\nBest F1:",round(best["f1"],4))
    print("Best MAE:",round(best["mae"],4))



