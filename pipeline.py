import json
with open('models/geometric_thresholds.json') as file:
    model = json.load(file)

import cv2
import numpy as np
import matplotlib.pyplot as plt

# PHASE 1 : PRETRAITEMENT
def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray, blurred

# PHASE 2 : EXTRACTION
def compare_thresholds(blurred):
    _, global_t = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mean = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 51, -5
    )

    gaussian = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 51, -5
    )

    return {
        "Global": global_t,
        "Otsu": otsu,
        "Adaptive Mean": mean,
        "Adaptive Gaussian": gaussian
    }

def extract_features(binary):
    contours, _ = cv2.findContours(
        binary.copy(), cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    features = []

    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / perimeter**2

        features.append({
            "contour": contour,
            "area": area,
            "perimeter": perimeter,
            "circularity": circularity,
            "bbox": cv2.boundingRect(contour)
        })

    return features

if __name__ == "__main__":
    image = cv2.imread("data/coins.png")

    if image is None:
        raise FileNotFoundError("Image introuvable")

    gray, blurred = preprocess(image)
    thresholds = compare_thresholds(blurred)

    plt.figure(figsize=(15, 9))

    for i, (name, binary) in enumerate(thresholds.items()):
        features = extract_features(binary)

        valid = [
            f for f in features
            if model["min_area"] <= f["area"] <= model["max_area"]
            and f["circularity"] >= model["min_circularity"]
        ]

        print(f"{name}: {len(valid)} objets valides")

        plt.subplot(2, 2, i + 1)
        plt.imshow(binary, cmap="gray")
        plt.title(f"{name} - {len(valid)} objets")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("results/thresholds_comparison.png", dpi=150)
    plt.show()

# PHASE 4 : RECONNAISSANCE PROVISOIRE
def recognize(image, features):
    output = image.copy()

    valid = [
        f for f in features
        if model["min_area"] <= f["area"] <= model["max_area"]
        and f["circularity"] >= model["min_circularity"]
    ]

    valid.sort(key=lambda f: (f["bbox"][1], f["bbox"][0]))

    for i, f in enumerate(valid, 1):
        x, y, w, h = f["bbox"]

        cv2.drawContours(
            output, [f["contour"]], -1, (0, 255, 0), 2
        )

        cv2.rectangle(
            output, (x, y), (x+w, y+h), (255, 0, 0), 1
        )

        cv2.putText(
            output, str(i), (x, max(12, y-4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 0, 255), 1
        )

    return output, valid


if __name__ == "__main__":
    import pandas as pd

    image = cv2.imread("data/coins.png")
    gray, blurred = preprocess(image)

    binary = compare_thresholds(blurred)["Adaptive Mean"]
    features = extract_features(binary)

    output, valid = recognize(image, features)

    rows = []

    for i, f in enumerate(valid, 1):
        rows.append({
            "ID": i,
            "Area": round(f["area"], 2),
            "Perimeter": round(f["perimeter"], 2),
            "Circularity": round(f["circularity"], 3)
        })

    df = pd.DataFrame(rows)
    df.to_csv("results/features.csv", index=False)

    print(df.to_string(index=False))
    print("\nTotal detected:", len(valid))

    cv2.imwrite("results/detection.png", output)

    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title(f"CoinVision - {len(valid)} coins detected")
    plt.axis("off")
    plt.show()


