import streamlit as st
import cv2
import numpy as np
import joblib
from pathlib import Path
from robustness_test import predict
from coin_classifier import validate_boxes

st.set_page_config(
    page_title="CoinVision",
    page_icon="🪙",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.hero {
    background: #142b46;
    padding: 24px 30px;
    border-radius: 12px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    margin: 0;
    padding: 0;
    font-size: 34px;
}
.hero p {
    color: #cbd5e1;
    margin: 6px 0 0;
}
.stButton > button {
    background: #142b46;
    color: white;
    border: none;
    min-height: 45px;
    border-radius: 8px;
}
.stButton > button:hover {
    background: #24557a;
    color: white;
}
.result {
    text-align: center;
    background: #eaf6f2;
    padding: 15px;
    border-radius: 10px;
    color: #176b53;
    margin: 15px 0;
}
.result h1 {
    color: #176b53;
    font-size: 45px;
    margin: 0;
    padding: 0;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("models/coin_classifier.joblib")

model = load_model()

st.markdown("""
<div class="hero">
    <h1>CoinVision</h1>
    <p>Detection et comptage automatique de pieces de monnaie</p>
</div>
""", unsafe_allow_html=True)

source = st.radio(
    "Source de l'image",
    ["Images du dataset", "Importer une image"],
    horizontal=True
)

image = None
image_key = None

if source == "Images du dataset":

    images = sorted(
        Path("data/test").glob("*.jpg")
    )

    if images:
        selected = st.selectbox(
            "Selectionner une image",
            images,
            format_func=lambda p: p.name
        )

        image = cv2.imread(
            str(selected),
            cv2.IMREAD_COLOR |
            cv2.IMREAD_IGNORE_ORIENTATION
        )

        image_key = str(selected)

    else:
        st.warning("Aucune image disponible.")

else:

    uploaded = st.file_uploader(
        "Importer une image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        raw = uploaded.getvalue()

        image = cv2.imdecode(
            np.frombuffer(raw, dtype=np.uint8),
            cv2.IMREAD_COLOR |
            cv2.IMREAD_IGNORE_ORIENTATION
        )

        image_key = (uploaded.name, raw)

if image is not None:

    if st.session_state.get("image_key") != image_key:
        st.session_state["image_key"] = image_key
        st.session_state.pop("detection", None)

    if st.button(
        "Detecter les pieces",
        use_container_width=True
    ):

        with st.spinner("Detection en cours..."):

            resized, predictions = predict(image)

            candidates = predictions["Hybrid Optimized"]

            accepted, _ = validate_boxes(
                resized,
                candidates,
                model
            )

            output = resized.copy()

            for i, box in enumerate(accepted, 1):

                x1, y1, x2, y2 = map(int, box)

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    (0, 200, 0),
                    2
                )

                cv2.putText(
                    output,
                    str(i),
                    (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 200, 0),
                    2
                )

            st.session_state["detection"] = (
                resized,
                output,
                len(accepted)
            )

    if "detection" in st.session_state:

        original, output, count = (
            st.session_state["detection"]
        )

        st.markdown(f"""
        <div class="result">
            Nombre de pieces detectees
            <h1>{count}</h1>
        </div>
        """, unsafe_allow_html=True)

        left, right = st.columns(2)

        with left:
            st.subheader("Image originale")
            st.image(
                original,
                channels="BGR",
                use_container_width=True
            )

        with right:
            st.subheader("Resultat de detection")
            st.image(
                output,
                channels="BGR",
                use_container_width=True
            )

    else:

        st.subheader("Image selectionnee")

        left, center, right = st.columns([1, 2, 1])

        with center:
            st.image(
                image,
                channels="BGR",
                use_container_width=True
            )

elif image_key is not None:
    st.error("Impossible de lire cette image.")

st.divider()

st.caption(
    "CoinVision | Vision par ordinateur - Methodes classiques"
)
