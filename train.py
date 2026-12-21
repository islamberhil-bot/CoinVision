import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from pipeline import extract_features


def resize_image(image):
    h, w = image.shape[:2]
    scale = 800 / max(h, w)
    resized = cv2.resize(
        image, (round(w * scale), round(h * scale)),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    return resized


def read_annotations(xml, width, height):
    root = ET.parse(xml).getroot()
    ow = float(root.findtext("size/width"))
    oh = float(root.findtext("size/height"))

    boxes = []

    for obj in root.findall("object"):
        b = obj.find("bndbox")
        boxes.append((
            float(b.findtext("xmin")) * width / ow,
            float(b.findtext("ymin")) * height / oh,
            float(b.findtext("xmax")) * width / ow,
            float(b.findtext("ymax")) * height / oh
        ))

    return boxes


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0



def segment(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, 101, 5
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel,
        iterations=2
    )

    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    # Remplissage des trous internes
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    filled = np.zeros_like(binary)

    for contour in contours:
        if cv2.contourArea(contour) >= 100:
            cv2.drawContours(
                filled, [contour], -1, 255, -1
            )

    # Transformee de distance
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed, find_boundaries

    distance = ndi.distance_transform_edt(filled > 0)

    coordinates = peak_local_max(
        distance,
        min_distance=12,
        threshold_abs=8,
        labels=filled
    )

    markers = np.zeros(filled.shape, dtype=np.int32)

    for i, (y, x) in enumerate(coordinates, 1):
        markers[y, x] = i

    labels = watershed(
        -distance, markers, mask=filled > 0
    )

    output = np.uint8(labels > 0) * 255
    output[find_boundaries(labels, mode="inner")] = 0

    return output


if __name__ == "__main__":
    rows = []
    total_objects = 0

    images = sorted(
        p for p in Path("data/train").iterdir()
        if p.suffix.lower() == ".jpg"
    )

    for index, path in enumerate(images, 1):
        xml = path.with_suffix(".xml")

        if not xml.exists():
            continue

        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)

        if image is None:
            continue

        image = resize_image(image)
        h, w = image.shape[:2]

        boxes = read_annotations(xml, w, h)
        features = extract_features(segment(image))

        total_objects += len(boxes)
        matches = []

        for fi, f in enumerate(features):
            x, y, bw, bh = f["bbox"]
            pred = (x, y, x+bw, y+bh)

            for bi, box in enumerate(boxes):
                score = iou(pred, box)

                if score >= 0.5:
                    matches.append((score, fi, bi))

        used_features = set()
        used_boxes = set()

        for score, fi, bi in sorted(matches, reverse=True):
            if fi in used_features or bi in used_boxes:
                continue

            used_features.add(fi)
            used_boxes.add(bi)

            f = features[fi]

            rows.append({
                "image": path.name,
                "area": f["area"],
                "normalized_area": f["area"] / (h*w),
                "circularity": f["circularity"],
                "iou": score
            })

        print(
            f"[{index}/{len(images)}] {path.name}: "
            f"{len(used_boxes)}/{len(boxes)} matched"
        )

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No valid matching contours")

    df.to_csv("results/training_features.csv", index=False)

    model = {
        "min_normalized_area": float(
            df["normalized_area"].quantile(0.01) * 0.8
        ),
        "max_normalized_area": float(
            df["normalized_area"].quantile(0.99) * 1.2
        ),
        "min_circularity": float(
            df["circularity"].quantile(0.05) * 0.9
        ),
        "image_size": 800,
        "block_size": 101,
        "threshold_c": 5
    }

    with open("models/trained_model.json", "w") as f:
        json.dump(model, f, indent=4)

    print("\n=== TRAINING RESULTS ===")
    print("Images:", len(images))
    print("Ground truth objects:", total_objects)
    print("Matched objects:", len(df))
    print("Mean IoU:", round(df["iou"].mean(), 4))
    print(json.dumps(model, indent=4))


