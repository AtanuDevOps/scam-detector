import io
import json
import math
import re
import unicodedata
from pathlib import Path
from urllib.error import URLError

import streamlit as st
from PIL import Image, ImageOps


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "saved_model" / "ensemble"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000


@st.cache_resource
def load_models():
    from joblib import load
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    with (MODEL_DIR / "config.json").open(encoding="utf-8") as source:
        config = json.load(source)
    with (MODEL_DIR / "A_current_bilstm_tokenizer.json").open(
        encoding="utf-8"
    ) as source:
        tokenizer = tokenizer_from_json(source.read())

    model_a = load_model(MODEL_DIR / "A_current_bilstm.keras")
    vectorizer_c = load(MODEL_DIR / "C_char_tfidf.joblib")
    model_c = load(MODEL_DIR / "C_logistic_regression.joblib")
    return model_a, tokenizer, vectorizer_c, model_c, config, pad_sequences


@st.cache_resource
def load_ocr_reader():
    import easyocr

    return easyocr.Reader(["bn", "en"], gpu=False, quantize=True, verbose=False)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = "".join(
        " " if unicodedata.category(character).startswith("P") else character
        for character in text
    )
    return re.sub(r"\s+", " ", text).strip()


def predict_scam_probability(text: str) -> tuple[float, float]:
    model_a, tokenizer, vectorizer_c, model_c, config, pad_sequences = load_models()

    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(
        sequences,
        maxlen=config["max_length"],
        padding=config["padding"],
        truncating=config["truncating"],
    )
    probability_a = float(model_a.predict(padded, verbose=0).reshape(-1)[0])

    normalized = normalize_text(text)
    probability_c = float(
        model_c.predict_proba(vectorizer_c.transform([normalized]))[0][1]
    )
    probability = (
        config["weight_a"] * probability_a
        + config["weight_c"] * probability_c
    )
    if not math.isfinite(probability):
        raise ValueError("The ensemble returned an invalid probability.")
    return (
        min(max(float(probability), 0.0), 1.0),
        float(config["threshold"]),
    )


def create_image_preview(image_bytes: bytes) -> bytes:
    image = load_rgb_image(image_bytes)
    image.thumbnail((800, 800), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=78, optimize=True)
    return output.getvalue()


def load_rgb_image(image_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image_bytes)) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("Please attach a PNG or JPG/JPEG screenshot.")
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("This image is too large to process safely.")
        return ImageOps.exif_transpose(source).convert("RGB")


def prepare_ocr_image(image_bytes: bytes) -> Image.Image:
    image = load_rgb_image(image_bytes)
    width, height = image.size
    if max(width, height) > 1600:
        scale = 1600 / max(width, height)
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    width, height = image.size
    if max(width, height) < 1200:
        scale = min(2.0, 1200 / max(width, height))
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image


def extract_text_from_image(image: Image.Image) -> str:
    import numpy as np

    reader = load_ocr_reader()
    results = reader.readtext(
        np.asarray(image),
        detail=0,
        paragraph=True,
        width_ths=0.25,
        height_ths=0.7,
        y_ths=0.5,
        add_margin=0.1,
    )
    extracted = "\n".join(
        str(result).strip() for result in results if str(result).strip()
    ).strip()
    for pattern, replacement in (
        (r"accountwillbe", "account will be"),
        (r"accountwill", "account will"),
        (r"willbe", "will be"),
        (r"sendyour", "send your"),
        (r"verifynow", "verify now"),
        (r"PINat", "PIN at"),
        (r"PINnow", "PIN now"),
        (r"suspendedtoday", "suspended today"),
        (r"blockedtoday", "blocked today"),
    ):
        extracted = re.sub(pattern, replacement, extracted, flags=re.IGNORECASE)
    characters = list(extracted)
    for index, character in enumerate(characters):
        if (
            character == "]"
            and index > 0
            and "\u0980" <= characters[index - 1] <= "\u09ff"
        ):
            characters[index] = "\u0964"
    return "".join(characters)


def render_result_card(probability: float, threshold: float) -> None:
    is_scam = probability >= threshold
    result_label = "SCAM" if is_scam else "SAFE"
    result_class = "scam" if is_scam else "safe"

    if probability < 0.4:
        risk_level = "Low"
        risk_class = "low"
    elif probability <= 0.7:
        risk_level = "Medium"
        risk_class = "medium"
    else:
        risk_level = "High"
        risk_class = "high"

    safety_tip = (
        "Do not click links, share your PIN/OTP, or send money."
        if is_scam
        else "This looks lower risk, but verify through official channels if unsure."
    )
    percentage = probability * 100
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-badge {result_class}">{result_label}</div>
            <div class="probability">{percentage:.1f}<span>%</span></div>
            <div class="probability-label">Scam probability</div>
            <div class="progress-track" role="meter"
                 aria-label="Scam probability" aria-valuemin="0"
                 aria-valuemax="100" aria-valuenow="{percentage:.1f}">
                <div class="progress-fill {result_class}"
                     style="width: {percentage:.1f}%"></div>
            </div>
            <div class="risk-chip {risk_class}">{risk_level} risk</div>
            <div class="safety-tip">{safety_tip}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Scam Detector BD",
    page_icon="🛡️",
    layout="centered",
)
st.markdown(
    """
    <style>
    section.main > div.block-container {
        max-width: 800px;
        padding-top: 1.5rem;
        padding-bottom: 6rem;
    }
    .app-heading {
        display: flex;
        align-items: center;
        gap: .65rem;
        font-size: 1.35rem;
        font-weight: 750;
        letter-spacing: -.025em;
    }
    .beta-badge {
        border: 1px solid rgba(95, 110, 140, .28);
        border-radius: 999px;
        padding: .16rem .5rem;
        font-size: .68rem;
        font-weight: 650;
        letter-spacing: .04em;
        opacity: .8;
    }
    .welcome {
        text-align: center;
        padding: 2.5rem 0 1rem;
    }
    .welcome .shield {
        font-size: 2.6rem;
        line-height: 1;
    }
    .welcome h1 {
        margin: .75rem 0 .45rem;
        font-size: clamp(2rem, 7vw, 2.8rem);
        letter-spacing: -.045em;
    }
    .welcome p {
        opacity: .72;
        line-height: 1.6;
    }
    .welcome p {
        max-width: 550px;
        margin: 0 auto;
    }
    .result-card {
        border: 1px solid rgba(127, 127, 127, .24);
        background: var(--secondary-background-color);
        color: var(--text-color);
        border-radius: 18px;
        padding: 1.25rem 1.4rem;
        margin: .3rem 0 .7rem;
        box-shadow: 0 8px 26px rgba(28, 43, 74, .08);
    }
    .result-badge, .risk-chip {
        display: inline-block;
        border-radius: 999px;
        padding: .35rem .72rem;
        font-weight: 750;
    }
    .result-badge { font-size: .85rem; letter-spacing: .04em; }
    .result-badge.scam, .risk-chip.high {
        color: #9b1c24;
        background: #ffeded;
    }
    .result-badge.safe, .risk-chip.low {
        color: #12643c;
        background: #e8f7ed;
    }
    .risk-chip.medium {
        color: #795000;
        background: #fff2d2;
    }
    .probability {
        margin-top: .8rem;
        font-size: 2.6rem;
        line-height: 1.1;
        font-weight: 760;
        letter-spacing: -.04em;
    }
    .probability span { font-size: 1.3rem; margin-left: .1rem; }
    .probability-label { opacity: .68; font-size: .88rem; margin-top: .2rem; }
    .progress-track {
        height: 9px;
        overflow: hidden;
        margin: .85rem 0 1rem;
        border-radius: 999px;
        background: rgba(127, 127, 127, .2);
    }
    .progress-fill { height: 100%; border-radius: inherit; }
    .progress-fill.scam { background: linear-gradient(90deg, #f39850, #df3b45); }
    .progress-fill.safe { background: linear-gradient(90deg, #56c68b, #16804d); }
    .risk-chip { font-size: .82rem; }
    .safety-tip { opacity: .8; font-size: .91rem; line-height: 1.5; margin-top: .9rem; }
    [data-testid="stChatInput"] {
        border-radius: 18px;
        box-shadow: 0 5px 24px rgba(28, 43, 74, .1);
    }
    .stButton > button { border-radius: 12px; min-height: 2.6rem; }
    @media (prefers-color-scheme: dark) {
        .result-card { box-shadow: 0 8px 26px rgba(0, 0, 0, .22); }
        .result-badge.scam, .risk-chip.high { color: #ffb5b9; background: #48272b; }
        .result-badge.safe, .risk-chip.low { color: #9be2b6; background: #1d3b2c; }
        .risk-chip.medium { color: #f1d18b; background: #42371f; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("next_message_id", 0)

heading, new_chat_column = st.columns([5, 1.3], vertical_alignment="center")
with heading:
    st.markdown(
        '<div class="app-heading">🛡️ Scam Detector BD '
        '<span class="beta-badge">BETA</span></div>',
        unsafe_allow_html=True,
    )
with new_chat_column:
    if st.button("＋ New chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

messages = st.session_state["messages"]
examples = (
    ("বাংলা scam", "আপনার অ্যাকাউন্ট বন্ধ হবে। পুরস্কার পেতে এখনই এই লিংকে ক্লিক করুন।"),
    ("English scam", "Your bank account is suspended. Click this link now to claim your cash prize!"),
    ("Normal message", "আজ বিকেলে দেখা হবে। যাওয়ার আগে আমাকে একটা মেসেজ দিও।"),
)
selected_example = None

if not messages:
    st.markdown(
        """
        <div class="welcome">
            <div class="shield">🛡️</div>
            <h1>Check before you click.</h1>
            <p>Paste a suspicious message or attach a screenshot. Get a quick
               scam-risk check for Bangla, Banglish, and English.</p>
        </div>
        <div style="font-weight:650; margin:.5rem 0 .7rem">Try an example</div>
        """,
        unsafe_allow_html=True,
    )
    example_columns = st.columns(3)
    for column, (label, example) in zip(example_columns, examples):
        with column:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                if st.button(
                    "Check example",
                    key=f"example_{label}",
                    use_container_width=True,
                ):
                    selected_example = example

for message in messages:
    if message["role"] == "user":
        with st.chat_message("user"):
            if message["text"]:
                st.markdown(message["text"])
            if message["image"]:
                st.image(message["image"], caption=message["image_name"], width=280)
        continue

    kind = message["kind"]
    with st.chat_message("assistant"):
        if kind == "ocr_pending":
            try:
                with st.spinner("Reading screenshot text in Bangla and English..."):
                    image = prepare_ocr_image(message["image_bytes"])
                    extracted_text = extract_text_from_image(image)
                message["kind"] = "ocr_editor"
                message["text"] = "\n\n".join(
                    part for part in (message["note"], extracted_text) if part
                )
                del message["image_bytes"]
                st.rerun()
            except (
                Image.DecompressionBombError,
                ImportError,
                OSError,
                RuntimeError,
                URLError,
                ValueError,
            ) as error:
                message["kind"] = "error"
                message["error"] = (
                    f"Could not read this screenshot ({type(error).__name__}: {error}). "
                    "You can paste the message text into a new chat instead."
                )
                message.pop("image_bytes", None)
                st.rerun()
        elif kind == "analysis_pending":
            try:
                with st.spinner("Checking for scam signals..."):
                    probability, threshold = predict_scam_probability(message["text"])
                message["kind"] = "result"
                message["probability"] = probability
                message["threshold"] = threshold
                message["checked_text"] = message["text"]
                st.rerun()
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                message["kind"] = "error"
                message["error"] = (
                    f"Could not check this message ({type(error).__name__}: {error}). "
                    "Please try again."
                )
                st.rerun()
        elif kind == "ocr_editor":
            st.caption("Review or edit the screenshot text, then re-check it.")
            edited_text = st.text_area(
                "Text to check",
                value=message["text"],
                key=f"ocr_text_{message['id']}",
                height=150,
            )
            if st.button(
                "Re-check message",
                key=f"recheck_{message['id']}",
                type="primary",
                disabled=not edited_text.strip(),
            ):
                message["text"] = edited_text.strip()
                message["kind"] = "analysis_pending"
                message["from_image"] = True
                st.rerun()
        elif kind == "result":
            if message.get("from_image"):
                with st.expander("Text checked"):
                    st.text(message["checked_text"])
            render_result_card(message["probability"], message["threshold"])
        elif kind == "error":
            st.error(message["error"])

chat_input = st.chat_input(
    "Paste a message or attach a screenshot...",
    accept_file=True,
    file_type=["png", "jpg", "jpeg"],
)

submitted_text = ""
uploaded_image = None
uploaded_image_name = None
if chat_input is not None:
    submitted_text = chat_input.text.strip()
    if chat_input.files:
        uploaded_image = chat_input.files[0].getvalue()
        uploaded_image_name = chat_input.files[0].name
elif selected_example:
    submitted_text = selected_example

if submitted_text or uploaded_image is not None:
    if uploaded_image is not None:
        if len(uploaded_image) > MAX_UPLOAD_BYTES:
            st.error("Screenshots must be 5 MB or smaller.")
        else:
            try:
                preview = create_image_preview(uploaded_image)
            except (Image.DecompressionBombError, OSError, ValueError) as error:
                st.error(f"Could not open this screenshot: {error}")
            else:
                message_id = st.session_state["next_message_id"]
                st.session_state["next_message_id"] += 1
                messages.append(
                    {
                        "role": "user",
                        "text": submitted_text,
                        "image": preview,
                        "image_name": uploaded_image_name,
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "kind": "ocr_pending",
                        "id": message_id,
                        "note": submitted_text,
                        "image_bytes": uploaded_image,
                    }
                )
                st.rerun()
    else:
        message_id = st.session_state["next_message_id"]
        st.session_state["next_message_id"] += 1
        messages.extend(
            [
                {"role": "user", "text": submitted_text, "image": None},
                {
                    "role": "assistant",
                    "kind": "analysis_pending",
                    "id": message_id,
                    "text": submitted_text,
                    "from_image": False,
                },
            ]
        )
        st.rerun()

st.caption(
    "Disclaimer: This is an experimental AI check, not financial or legal advice. "
    "A SAFE result is not a guarantee. Verify through official channels."
)
