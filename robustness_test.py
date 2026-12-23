import cv2
import numpy as np
import pandas as pd
import json
import time

from pathlib import Path
from evaluate import detect
from hybrid import detect_hough, fuse_boxes, clean_boxes

rng = np.random.default_rng(42)

ROOT = Path("data/robustness")
RESULTS = Path("results/robustness")

ROOT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

with open("models/cleanup_model.json") as f:
    cleanup_model = json.load(f)


def generate_images():

    categories = [
        "uniform",
        "noise",
        "texture",
        "rectangles",
        "circles",
        "rings"
    ]

    for category in categories:

        folder = ROOT / category
        folder.mkdir(exist_ok=True)

        for i in range(10):

            bg = int(rng.integers(70, 230))

            image = np.full(
                (800, 800, 3),
                bg,
                dtype=np.uint8
            )

            if category == "noise":

                noise = rng.normal(
                    0, 10 + i * 3,
                    image.shape
                )

                image = np.clip(
                    image.astype(float) + noise,
                    0, 255
                ).astype(np.uint8)

            elif category == "texture":

                for _ in range(80):

                    x = int(rng.integers(0,800))
                    y = int(rng.integers(0,800))

                    color = tuple(
                        int(v) for v in
                        rng.integers(0,256,3)
                    )

                    cv2.line(
                        image,
                        (x,y),
                        (min(x+150,799),min(y+30,799)),
                        color,
                        2
                    )

            elif category == "rectangles":

                for _ in range(5):

                    x,y = map(
                        int,rng.integers(30,600,2)
                    )

                    w,h = map(
                        int,rng.integers(40,160,2)
                    )

                    color = tuple(
                        int(v) for v in
                        rng.integers(0,256,3)
                    )

                    cv2.rectangle(
                        image,
                        (x,y),
                        (x+w,y+h),
                        color,-1
                    )

            elif category in ["circles","rings"]:

                for _ in range(4):

                    x,y = map(
                        int,rng.integers(120,680,2)
                    )

                    r = int(rng.integers(25,100))

                    color = tuple(
                        int(v) for v in
                        rng.integers(0,256,3)
                    )

                    thickness = (
                        -1 if category == "circles"
                        else max(5,r//4)
                    )

                    cv2.circle(
                        image,(x,y),r,
                        color,thickness
                    )

            cv2.imwrite(
                str(folder / f"{category}_{i:02d}.png"),
                image
            )


def predict(image):

    resized, features = detect(image)

    wb = []

    for f in features:

        x,y,w,h = f["bbox"]

        wb.append((x,y,x+w,y+h))

    hb = detect_hough(resized)

    hybrid = fuse_boxes(wb,hb,0.3)

    optimized = clean_boxes(
        hybrid, **cleanup_model
    )

    return resized, {
        "Watershed": wb,
        "Hough": hb,
        "Hybrid": hybrid,
        "Hybrid Optimized": optimized
    }


def benchmark():

    rows = []

    paths = sorted(ROOT.glob("*/*.png"))

    for path in paths:

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(
                f"Image illisible: {path}"
            )

        start = time.perf_counter()

        resized, predictions = predict(image)

        elapsed = (
            time.perf_counter()-start
        )*1000

        for method, boxes in predictions.items():

            rows.append({
                "Image": path.name,
                "Category": path.parent.name,
                "Method": method,
                "Actual": 0,
                "Predicted": len(boxes),
                "FP": len(boxes),
                "False_alarm": int(len(boxes)>0),
                "All_methods_time_ms": elapsed
            })

        output = resized.copy()

        boxes = predictions["Hybrid Optimized"]

        for box in boxes:

            x1,y1,x2,y2 = map(int,box)

            cv2.rectangle(
                output,
                (x1,y1),(x2,y2),
                (0,0,255),2
            )

        cv2.imwrite(
            str(RESULTS / path.name),
            output
        )

        print(
            f"{path.name}: "
            f"Watershed={len(predictions['Watershed'])} | "
            f"Hough={len(predictions['Hough'])} | "
            f"Optimized={len(boxes)}"
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        "results/robustness_baseline.csv",
        index=False
    )

    summary = df.groupby("Method").agg(
        Images=("Image","count"),
        Total_FP=("FP","sum"),
        Images_with_FP=("False_alarm","sum"),
        False_alarm_rate=("False_alarm","mean")
    ).reset_index()

    summary["Correct_zero_rate"] = (
        1-summary["False_alarm_rate"]
    )

    summary.to_csv(
        "results/robustness_summary.csv",
        index=False
    )

    categories = df.groupby(
        ["Category","Method"]
    ).agg(
        Total_FP=("FP","sum"),
        False_alarm_rate=("False_alarm","mean")
    ).reset_index()

    categories.to_csv(
        "results/robustness_categories.csv",
        index=False
    )

    print("\n=== ROBUSTNESS BASELINE ===")
    print(summary.to_string(index=False))

    print("\n=== RESULTS BY CATEGORY ===")
    print(categories.to_string(index=False))

    print("\nBenchmark termine.")


if __name__ == "__main__":

    generate_images()
    benchmark()
