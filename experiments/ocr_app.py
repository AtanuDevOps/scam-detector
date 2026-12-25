from pathlib import Path

import streamlit as st
from joblib import load
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json

import evaluate
from ocr import extract_text_from_screenshot


EXPERIMENT_DIR = Path(__file__).resolve().parent
A_MODEL_PATH = EXPERIMENT_DIR / "A_current_bilstm.keras"
A_TOKENIZER_PATH = EXPERIMENT_DIR / "A_current_bilstm_tokenizer.json"
C_VECTORIZER_PATH = EXPERIMENT_DIR / "C_char_tfidf.joblib"
C_MODEL_PATH = EXPERIMENT_DIR / "C_logistic_regression.joblib"
A_WEIGHT = 0.20
C_WEIGHT = 0.80
THRESHOLD = 0.53


@st.cache_resource
def load_ensemble():
    model_a = load_model(A_MODEL_PATH)
    with open(A_TOKENIZER_PATH, encoding="utf-8") as source:
        tokenizer_a = tokenizer_from_json(source.read())
    vectorizer_c = load(C_VECTORIZER_PATH)
    model_c = load(C_MODEL_PATH)
    return model_a, tokenizer_a, vectorizer_c, model_c


def predict_ensemble(text: str) -> float:
    model_a, tokenizer_a, vectorizer_c, model_c = load_ensemble()
    padded = evaluate.sequence_arrays([text], tokenizer_a)
    probability_a = float(model_a.predict(padded, verbose=0)[0][0])

    normalized = evaluate.normalize_text(text)
    vectorized = vectorizer_c.transform([normalized])
    probability_c = float(model_c.predict_proba(vectorized)[0][1])
    return A_WEIGHT * probability_a + C_WEIGHT * probability_c


st.set_page_config(
    page_title="Scam Screenshot OCR",
    page_icon="shield",
    layout="centered",
)

st.title("Scam Screenshot OCR")
st.caption("EasyOCR (Bangla + English, CPU) with the 20% A / 80% C ensemble")

uploaded = st.file_uploader(
    "Upload a screenshot",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    preview = image.copy()
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    st.image(preview, caption=uploaded.name, use_container_width=True)

    if "ocr_text" not in st.session_state:
        st.session_state["ocr_text"] = ""

    if st.button("Extract text"):
        with st.spinner("Extracting Bangla and English text with EasyOCR..."):
            try:
                st.session_state["ocr_text"] = extract_text_from_screenshot(
                    uploaded.getvalue()
                )
            except Exception as error:
                st.error(f"OCR failed: {type(error).__name__}: {error}")

    edited_text = st.text_area(
        "Extracted text (editable)",
        value=st.session_state["ocr_text"],
        height=180,
    )
    st.session_state["ocr_text"] = edited_text

    exclude_sender = st.checkbox(
        "Exclude the first line (sender name) from classification",
        value=False,
    )

    if st.button("Check scam probability", disabled=not edited_text.strip()):
        try:
            classification_text = edited_text
            if exclude_sender:
                lines = edited_text.splitlines()
                classification_text = "\n".join(lines[1:]).strip()
            if not classification_text:
                st.warning("No text remains after excluding the first line.")
                st.stop()

            probability = predict_ensemble(classification_text)
            is_scam = probability >= THRESHOLD
            if is_scam:
                st.markdown(
                    "<p style='color:#d62728;font-size:2rem;font-weight:700;'>SCAM</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<p style='color:#188038;font-size:2rem;font-weight:700;'>LOOKS SAFE</p>",
                    unsafe_allow_html=True,
                )
            st.metric("Scam probability", f"{probability * 100:.2f}%")
            st.progress(min(max(probability, 0.0), 1.0))
        except Exception as error:
            st.error(f"Prediction failed: {type(error).__name__}: {error}")
