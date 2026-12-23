import cv2
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from train import read_annotations, iou
from hybrid import evaluate_boxes
from robustness_test import predict


MODEL_PATH = Path("models/coin_classifier.joblib")


# ==========================================
# 1. FEATURE EXTRACTION
# ==========================================

def describe(image, box):

    h,w = image.shape[:2]

    x1,y1,x2,y2 = map(int,box)

    x1 = max(0,x1)
    y1 = max(0,y1)
    x2 = min(w,x2)
    y2 = min(h,y2)

    if x2-x1 < 5 or y2-y1 < 5:
        return None

    crop = image[y1:y2,x1:x2]

    gray = cv2.cvtColor(
        crop,cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(gray,(64,64))

    # HOG: shape and gradient information

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    # LBP: local texture information

    lbp = local_binary_pattern(
        gray,8,1,method="uniform"
    )

    histogram,_ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11)
    )

    histogram = histogram.astype(float)
    histogram /= max(histogram.sum(),1)

    # Additional geometric and texture features

    yy,xx = np.indices(gray.shape)

    radius = np.sqrt(
        (xx-31.5)**2+(yy-31.5)**2
    )

    center = radius < 20

    ring = (
        (radius >= 24) &
        (radius <= 31)
    )

    edges = cv2.Canny(gray,50,150)

    extra = np.array([
        min(x2-x1,y2-y1)/max(x2-x1,y2-y1),
        gray.std()/255,
        gray[center].std()/255,
        gray[ring].std()/255,
        abs(
            gray[center].mean()-
            gray[ring].mean()
        )/255,
        np.mean(edges[center]>0),
        np.mean(edges[ring]>0)
    ])

    return np.concatenate([
        hog_features,
        histogram,
        extra
    ]).astype(np.float32)


# ==========================================
# 2. DATASET COLLECTION
# ==========================================

def collect(split):

    records = []

    paths = sorted(
        Path(f"data/{split}").glob("*.jpg")
    )

    if not paths:
        raise RuntimeError(
            f"Dataset missing: {split}"
        )

    for index,path in enumerate(paths,1):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR |
            cv2.IMREAD_IGNORE_ORIENTATION
        )

        if image is None:
            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        resized,predictions = predict(image)

        h,w = resized.shape[:2]

        gt = read_annotations(
            path.with_suffix(".xml"),w,h
        )

        boxes = predictions["Hybrid Optimized"]

        records.append({
            "image":resized,
            "boxes":boxes,
            "gt":gt,
            "negative":False,
            "name":path.name
        })

        print(
            f"{split} [{index}/{len(paths)}] "
            f"{path.name}"
        )

    return records


def collect_negatives(split):

    records = []

    for path in sorted(
        Path("data/robustness").glob("*/*.png")
    ):

        index = int(
            path.stem.rsplit("_",1)[-1]
        )

        if split == "train" and index >= 6:
            continue

        if split == "val" and index < 6:
            continue

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(
                f"Unreadable image: {path}"
            )

        resized,predictions = predict(image)

        records.append({
            "image":resized,
            "boxes":predictions["Hybrid Optimized"],
            "gt":[],
            "negative":True,
            "name":path.name
        })

    return records


# ==========================================
# 3. TRAINING SAMPLES
# ==========================================

def build_samples(records):

    X = []
    y = []

    for record in records:

        image = record["image"]
        gt = record["gt"]

        # Positive examples from annotations

        for box in gt:

            features = describe(image,box)

            if features is not None:
                X.append(features)
                y.append(1)

        # Positive and negative detector candidates

        for box in record["boxes"]:

            score = max(
                (iou(box,g) for g in gt),
                default=0
            )

            if score >= 0.5:
                label = 1

            elif score <= 0.2:
                label = 0

            else:
                continue

            features = describe(image,box)

            if features is not None:
                X.append(features)
                y.append(label)

    return np.asarray(X),np.asarray(y)


# ==========================================
# 4. EVALUATION
# ==========================================

def prepare_scores(records,classifier):

    scored = []

    for record in records:

        boxes = []
        features = []

        for box in record["boxes"]:

            vector = describe(
                record["image"],box
            )

            if vector is not None:
                boxes.append(box)
                features.append(vector)

        scores = (
            classifier.decision_function(
                np.asarray(features)
            )
            if features else np.array([])
        )

        scored.append({
            "boxes":boxes,
            "scores":scores,
            "gt":record["gt"],
            "negative":record["negative"]
        })

    return scored


def metrics(records,threshold):

    tp = fp = fn = 0
    negative_images = 0
    false_alarms = 0
    negative_fp = 0
    errors = []

    for record in records:

        boxes = [
            box for box,score in zip(
                record["boxes"],
                record["scores"]
            )
            if score >= threshold
        ]

        if record["negative"]:

            negative_images += 1
            negative_fp += len(boxes)
            false_alarms += int(len(boxes)>0)

        else:

            t,p,n,e,_ = evaluate_boxes(
                boxes,record["gt"]
            )

            tp += t
            fp += p
            fn += n
            errors.append(e)

    precision = tp/max(tp+fp,1)
    recall = tp/max(tp+fn,1)

    f1 = (
        2*precision*recall /
        max(precision+recall,1e-10)
    )

    return {
        "Threshold":threshold,
        "TP":tp,
        "FP":fp,
        "FN":fn,
        "Precision":precision,
        "Recall":recall,
        "F1":f1,
        "MAE":np.mean(errors),
        "Negative_FP":negative_fp,
        "FAR":false_alarms/max(negative_images,1),
        "Negative_images":negative_images
    }


# ==========================================
# 5. INFERENCE FUNCTION
# ==========================================

def validate_boxes(image,boxes,model):

    accepted = []
    rejected = []

    for box in boxes:

        features = describe(image,box)

        if features is None:
            rejected.append(box)
            continue

        score = model["classifier"].decision_function(
            features.reshape(1,-1)
        )[0]

        if score >= model["threshold"]:
            accepted.append(box)
        else:
            rejected.append(box)

    return accepted,rejected


# ==========================================
# 6. MAIN TRAINING
# ==========================================

def main():

    train_records = (
        collect("train") +
        collect_negatives("train")
    )

    val_records = (
        collect("val") +
        collect_negatives("val")
    )

    X,y = build_samples(train_records)

    print("\n=== TRAINING DATA ===")
    print("Samples:",len(y))
    print("Positive:",int(np.sum(y==1)))
    print("Negative:",int(np.sum(y==0)))
    print("Features:",X.shape[1])

    if len(np.unique(y)) != 2:
        raise RuntimeError(
            "Both classes are required"
        )

    results = []
    models = {}

    for c in [0.1,1,10]:

        classifier = make_pipeline(
            StandardScaler(),
            SVC(
                C=c,
                kernel="rbf",
                class_weight="balanced"
            )
        )

        classifier.fit(X,y)

        models[c] = classifier

        scored = prepare_scores(
            val_records,classifier
        )

        for threshold in np.arange(
            -1.0,1.01,0.1
        ):

            row = metrics(
                scored,float(threshold)
            )

            row["C"] = c

            results.append(row)

        print(f"SVM C={c}: training complete")

    df = pd.DataFrame(results)

    df.to_csv(
        "results/svm_grid_search.csv",
        index=False
    )

    # Baseline: retain all valid candidates

    baseline = metrics(
        scored,float("-inf")
    )

    print("\n=== VALIDATION BASELINE ===")
    print(pd.Series(baseline).to_string())

    # Preserve at least 95% of baseline recall

    min_recall = baseline["Recall"]*0.95

    eligible = df[
        df["Recall"] >= min_recall
    ]

    if eligible.empty:

        print(
            "\nNo SVM configuration preserves "
            "the required recall."
        )

        print("Existing model remains unchanged.")
        return

    eligible = eligible.sort_values(
        ["FAR","F1","MAE"],
        ascending=[True,False,True]
    )

    best = eligible.iloc[0]

    model = {
        "classifier":models[float(best["C"])],
        "threshold":float(best["Threshold"]),
        "feature_count":X.shape[1]
    }

    joblib.dump(model,MODEL_PATH)

    print("\n=== TOP 5 CONFIGURATIONS ===")

    print(
        eligible.head(5).to_string(index=False)
    )

    print("\n=== SELECTED SVM ===")
    print(best.to_string())

    comparison = pd.DataFrame([
        {"Method":"Hybrid Optimized",**baseline},
        {"Method":"Hybrid SVM",**best.to_dict()}
    ])

    comparison.to_csv(
        "results/svm_validation_comparison.csv",
        index=False
    )

    print("\n=== BEFORE / AFTER ===")

    print(comparison[[
        "Method","Precision","Recall",
        "F1","MAE","Negative_FP","FAR"
    ]].to_string(index=False))

    print("\nModel saved:",MODEL_PATH)


if __name__ == "__main__":
    main()
