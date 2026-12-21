import streamlit as st
import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path

from train import resize_image, segment
from pipeline import extract_features
from evaluate import detect
from hybrid import detect_hough, fuse_boxes, clean_boxes

with open("models/cleanup_model.json") as f:
    cleanup_model = json.load(f)


st.set_page_config(
    page_title="CoinVision",
    page_icon="",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid #dddddd;
    padding: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

with open("models/optimized_model.json") as f:
    model = json.load(f)

st.title("CoinVision")
st.caption("Object Detection and Counting with Classical Computer Vision")

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Module",
    ["Detection", "Methodes et traitements", "Performances"]
)

st.sidebar.divider()
st.sidebar.subheader("Modele geometrique")
st.sidebar.json(model)

def load_image():
    source = st.radio(
        "Source de l'image",
        ["Dataset", "Importer une image"],
        horizontal=True
    )

    if source == "Dataset":
        paths = sorted(Path("data/test").glob("*.jpg"))

        if not paths:
            st.warning("Dataset introuvable")
            return None

        path = st.selectbox(
            "Selectionner une image",
            paths,
            format_func=lambda p: p.name
        )

        return cv2.imread(
            str(path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

    uploaded = st.file_uploader(
        "Importer une image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        array = np.frombuffer(
            uploaded.getvalue(), np.uint8
        )

        return cv2.imdecode(
            array,
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

    return None


def show_image(image, caption):
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    st.image(
        image,
        caption=caption,
        use_container_width=True
    )


if page == "Detection":

    st.header("Detection et comptage")

    image = load_image()

    if image is not None:


        import time

        method = st.selectbox(
            "Methode de detection",
            ["Hybrid Optimized", "Hybrid", "Watershed", "Hough Circles"]
        )

        start = time.perf_counter()

        resized = resize_image(image)

        if method == "Watershed":
            resized, features = detect(image)
            boxes = []

            for f in features:
                x,y,bw,bh = f["bbox"]
                boxes.append((x,y,x+bw,y+bh))

        elif method == "Hough Circles":
            boxes = detect_hough(resized)

        else:
            resized, features = detect(image)

            watershed = []

            for f in features:
                x,y,bw,bh = f["bbox"]
                watershed.append((x,y,x+bw,y+bh))

            hough = detect_hough(resized)

            boxes = fuse_boxes(
                watershed,hough,threshold=0.3
            )

        if method == "Hybrid Optimized":
            boxes = clean_boxes(
                boxes, **cleanup_model
            )

        elapsed = (time.perf_counter()-start)*1000

        output = resized.copy()
        h,w = resized.shape[:2]

        rows = []

        boxes = sorted(
            boxes,key=lambda b:(b[1],b[0])
        )

        for i,box in enumerate(boxes,1):

            x1,y1,x2,y2 = map(int,box)

            cv2.rectangle(
                output,(x1,y1),(x2,y2),
                (0,255,0),2
            )

            cv2.putText(
                output,f"#{i}",
                (max(0,x1),max(18,y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,(0,255,0),2
            )

            rows.append({
                "ID":i,
                "X":x1,
                "Y":y1,
                "Largeur":x2-x1,
                "Hauteur":y2-y1,
                "Methode":method
            })

        a,b,c,d = st.columns(4)

        a.metric("Objets detectes",len(boxes))
        b.metric("Temps",f"{elapsed:.1f} ms")
        c.metric("Resolution",f"{w} x {h}")
        d.metric("Methode",method)

        left,right = st.columns(2)

        with left:
            show_image(resized,"Image originale")

        with right:
            show_image(output,"Detection finale")

        st.subheader("Objets localises")

        df = pd.DataFrame(rows)

        st.dataframe(df,use_container_width=True)

        _,encoded = cv2.imencode(".png",output)

        a,b = st.columns(2)

        a.download_button(
            "Telecharger la detection",
            encoded.tobytes(),
            "detection.png",
            "image/png"
        )

        b.download_button(
            "Exporter les resultats",
            df.to_csv(index=False),
            "detections.csv",
            "text/csv"
        )

        st.subheader("Comparaison des methodes")

        _,wf = detect(image)
        wb = []

        for f in wf:
            x,y,bw,bh = f["bbox"]
            wb.append((x,y,x+bw,y+bh))

        hb = detect_hough(resized)
        hybrid = fuse_boxes(wb,hb,0.3)

        comparison = {
            "Watershed":wb,
            "Hough Circles":hb,
            "Hybrid":hybrid,
            "Hybrid Optimized":clean_boxes(
                hybrid, **cleanup_model
            )
        }

        cols = st.columns(4)

        for col,(name,preds) in zip(
            cols,comparison.items()
        ):

            result = resized.copy()

            for box in preds:
                x1,y1,x2,y2 = map(int,box)

                cv2.rectangle(
                    result,(x1,y1),(x2,y2),
                    (0,255,0),2
                )

            with col:
                st.metric(name,len(preds))
                show_image(result,name)

        if method == "Watershed":
            st.subheader("Caracteristiques geometriques")

            geometry = pd.DataFrame([
                {
                    "Aire":f["area"],
                    "Perimetre":f["perimeter"],
                    "Circularite":f["circularity"]
                }
                for f in features
            ])

            st.dataframe(
                geometry,use_container_width=True
            )


elif page == "Methodes et traitements":

    st.header("Pipeline de traitement")

    image = load_image()

    if image is not None:

        image = resize_image(image)

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        gaussian = cv2.GaussianBlur(
            gray, (5,5), 0
        )

        tab1,tab2,tab3,tab4 = st.tabs([
            "Pretraitement",
            "Seuillage",
            "Watershed",
            "Apprentissage"
        ])

        with tab1:

            filters = {
                "Niveaux de gris": gray,
                "Filtre moyen": cv2.blur(gray,(5,5)),
                "Filtre gaussien": gaussian,
                "Filtre median": cv2.medianBlur(gray,5),
                "Filtre bilateral": cv2.bilateralFilter(
                    gray,9,75,75
                )
            }

            cols = st.columns(3)

            for i,(name,img) in enumerate(filters.items()):
                with cols[i%3]:
                    show_image(img,name)

            st.info(
                "Le filtre gaussien reduit les variations "
                "locales avant la segmentation."
            )

        with tab2:

            _,global_t = cv2.threshold(
                gaussian,100,255,cv2.THRESH_BINARY
            )

            _,otsu = cv2.threshold(
                gaussian,0,255,
                cv2.THRESH_BINARY+cv2.THRESH_OTSU
            )

            mean = cv2.adaptiveThreshold(
                gaussian,255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY_INV,101,5
            )

            gauss = cv2.adaptiveThreshold(
                gaussian,255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,101,5
            )

            methods = {
                "Global":global_t,
                "Otsu":otsu,
                "Adaptive Mean inverse":mean,
                "Adaptive Gaussian inverse":gauss
            }

            cols = st.columns(2)

            for i,(name,img) in enumerate(methods.items()):
                with cols[i%2]:
                    show_image(img,name)

        with tab3:

            binary = segment(image)

            a,b = st.columns(2)

            with a:
                show_image(mean,"Avant Watershed")

            with b:
                show_image(binary,"Apres Watershed")

            st.info(
                "Watershed separe les regions fusionnees "
                "en utilisant des marqueurs et une "
                "transformee de distance."
            )

        with tab4:

            st.subheader("Seuils geometriques optimises")
            st.json(model)

            st.latex(r"C=\frac{4\pi A}{P^2}")

            st.latex(
                r"A_{norm}=\frac{A}{H\times W}"
            )

            st.write(
                "Calibration statistique par percentiles "
                "puis optimisation Grid Search."
            )

            path = Path("results/grid_search.csv")

            if path.exists():
                df = pd.read_csv(path)
                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )


elif page == "Performances":

    st.header("Evaluation du modele")

    comparison_path = Path(
        "results/methods_comparison.csv"
    )

    if comparison_path.exists():

        st.subheader("Comparaison sur la validation")

        comparison_df = pd.read_csv(comparison_path)

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        st.bar_chart(
            comparison_df.set_index("Method")[
                ["Precision","Recall","F1"]
            ]
        )

    st.subheader("Hybrid Optimized - Validation")

    a,b,c,d = st.columns(4)

    a.metric("Precision","93.51%")
    b.metric("Recall","93.51%")
    c.metric("F1-score","93.51%")
    d.metric("MAE","1.00")

    cleanup_path = Path(
        "results/cleanup_optimization.csv"
    )

    if cleanup_path.exists():
        st.dataframe(
            pd.read_csv(cleanup_path).head(10),
            use_container_width=True
        )

    st.subheader("Test initial - Watershed")

    path = Path("results/test_metrics.csv")

    if path.exists():

        df = pd.read_csv(path)

        tp = df["TP"].sum()
        fp = df["FP"].sum()
        fn = df["FN"].sum()

        precision = tp/max(tp+fp,1)
        recall = tp/max(tp+fn,1)

        f1 = 2*precision*recall/max(
            precision+recall,1e-10
        )

        mae = df["Count_error"].mean()

        a,b,c,d = st.columns(4)

        a.metric("Precision",f"{precision:.2%}")
        b.metric("Recall",f"{recall:.2%}")
        c.metric("F1-score",f"{f1:.2%}")
        d.metric("MAE",f"{mae:.2f}")

        st.subheader("Comparaison du comptage")

        st.bar_chart(
            df.set_index("Image")[["Actual","Predicted"]]
        )

        st.subheader("Resultats par image")

        st.dataframe(df,use_container_width=True)

        st.subheader("Analyse des erreurs")

        st.bar_chart(pd.DataFrame({
            "Objets":[tp,fp,fn]
        },index=["TP","FP","FN"]))

        st.download_button(
            "Exporter les metriques",
            df.to_csv(index=False),
            "test_metrics.csv",
            "text/csv"
        )

    else:
        st.warning("Evaluation non disponible")

st.divider()
st.caption(
    "CoinVision | Computer Vision | EMSI | 2026-2027"
)
