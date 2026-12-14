# Run with: python -m streamlit run app.py

import json
import os

import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


@st.cache_resource
def load_resources():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "saved_model", "scam_detector.keras")
    tokenizer_path = os.path.join(base_dir, "saved_model", "tokenizer.json")
    config_path = os.path.join(base_dir, "saved_model", "config.json")

    model = load_model(model_path)
    with open(tokenizer_path, encoding="utf-8") as tokenizer_file:
        tokenizer = tokenizer_from_json(tokenizer_file.read())
    with open(config_path, encoding="utf-8") as config_file:
        config = json.load(config_file)

    return model, tokenizer, config


def extract_text_from_image(image: bytes) -> str | None:
    return None


def render_result_card(probability: float) -> None:
    is_scam = probability >= 0.5
    result_label = "SCAM DETECTED" if is_scam else "LOOKS SAFE"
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
        "Do not click links, share PIN/OTP or send money."
        if is_scam
        else "Still verify through official channels if unsure."
    )
    percentage = probability * 100

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-badge {result_class}">{result_label}</div>
            <div class="probability">{percentage:.2f}<span>%</span></div>
            <div class="probability-label">Scam probability</div>
            <div class="progress-track">
                <div class="progress-fill {result_class}" style="width: {percentage:.2f}%"></div>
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
    .stApp {
        background:
            radial-gradient(ellipse at 50% 0%, #e8efff 0, transparent 38%),
            #f7f8fc;
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 760px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    [data-testid="stSidebar"] {
        background: #f0f3fa;
    }
    .welcome-header {
        text-align: center;
        padding: 2.4rem 0 1.4rem;
    }
    .welcome-header .shield {
        font-size: 3rem;
        line-height: 1;
    }
    .welcome-header h1 {
        margin: 0.6rem 0;
        color: #17233c;
        font-size: 2.6rem;
        letter-spacing: -0.04em;
    }
    .welcome-header p {
        color: #68748a;
        font-size: 1.05rem;
        line-height: 1.6;
        max-width: 560px;
        margin: 0 auto;
    }
    .example-heading {
        color: #25324a;
        font-size: 1rem;
        font-weight: 650;
        margin: 1rem 0 0.7rem;
    }
    .result-card {
        border: 1px solid #e5e9f2;
        background: #fff;
        border-radius: 18px;
        padding: 1.35rem 1.45rem;
        box-shadow: 0 8px 26px rgba(28, 43, 74, 0.07);
        margin: 0.35rem 0 0.5rem;
    }
    .result-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.42rem 0.8rem;
        font-weight: 800;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
    }
    .result-badge.scam {
        color: #a32128;
        background: #fff0ef;
    }
    .result-badge.safe {
        color: #167043;
        background: #eaf8ef;
    }
    .probability {
        margin-top: 0.9rem;
        font-size: 2.8rem;
        line-height: 1.1;
        font-weight: 760;
        letter-spacing: -0.04em;
        color: #18243a;
    }
    .probability span {
        font-size: 1.45rem;
        margin-left: 0.1rem;
    }
    .probability-label {
        color: #758096;
        font-size: 0.88rem;
        margin-top: 0.2rem;
    }
    .progress-track {
        height: 9px;
        overflow: hidden;
        margin: 0.85rem 0 1rem;
        border-radius: 999px;
        background: #edf0f5;
    }
    .progress-fill {
        height: 100%;
        border-radius: inherit;
    }
    .progress-fill.scam {
        background: linear-gradient(90deg, #f39850, #df3b45);
    }
    .progress-fill.safe {
        background: linear-gradient(90deg, #56c68b, #16804d);
    }
    .risk-chip {
        display: inline-block;
        border-radius: 999px;
        padding: 0.32rem 0.7rem;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .risk-chip.low {
        color: #17653e;
        background: #e8f7ed;
    }
    .risk-chip.medium {
        color: #8a5700;
        background: #fff4d8;
    }
    .risk-chip.high {
        color: #a32128;
        background: #fff0ef;
    }
    .safety-tip {
        color: #59667b;
        font-size: 0.91rem;
        line-height: 1.5;
        margin-top: 0.9rem;
    }
    [data-testid="stChatInput"] {
        border-radius: 18px;
        box-shadow: 0 5px 24px rgba(28, 43, 74, 0.1);
    }
    .stButton > button {
        border-radius: 12px;
        min-height: 2.6rem;
        border-color: #e1e6f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🛡️ Scam Detector BD")
    st.caption("A quick check for suspicious Bangla and English messages.")
    st.divider()
    st.markdown("### Stay safe")
    st.markdown(
        "- Never share your PIN or one-time password.\n"
        "- Avoid unexpected links and urgent payment requests.\n"
        "- Verify messages with the organization through its official channels."
    )
    st.caption("Your message and image are checked by the model in this app.")
    if st.session_state.get("chat_history"):
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

st.session_state.setdefault("chat_history", [])
chat_history = st.session_state["chat_history"]

examples = (
    (
        "বাংলা scam",
        "আপনার বিকাশ অ্যাকাউন্ট বন্ধ হবে। পুরস্কার পেতে এখনই এই লিংকে ক্লিক করুন।",
        "অ্যাকাউন্ট বন্ধের ভয় দেখিয়ে লিংকে ক্লিক করতে বলছে",
    ),
    (
        "English scam",
        "Your bank account is suspended. Click this link now to claim your cash prize!",
        "Urgent account warnings and surprise prizes",
    ),
    (
        "Normal message",
        "আজ বিকেলে দেখা হবে। যাওয়ার আগে আমাকে একটা মেসেজ দিও।",
        "A casual message from someone you know",
    ),
)

selected_example = None
if not chat_history:
    st.markdown(
        """
        <div class="welcome-header">
            <div class="shield">🛡️</div>
            <h1>Scam Detector BD</h1>
            <p>Paste a suspicious message or upload a screenshot. We'll tell you if it's a scam.</p>
        </div>
        <div class="example-heading">Try an example</div>
        """,
        unsafe_allow_html=True,
    )
    example_columns = st.columns(3)
    for column, (label, example, description) in zip(example_columns, examples):
        with column:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.caption(description)
                if st.button(
                    "Check this message",
                    key=f"example_{label}",
                    use_container_width=True,
                ):
                    selected_example = example
else:
    st.markdown("### 🛡️ Scam Detector BD")

for entry in chat_history:
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            if entry["text"]:
                st.markdown(entry["text"])
            if entry["image"]:
                st.image(entry["image"], caption=entry["image_name"], width=280)
        elif entry["kind"] == "image_info":
            st.info(entry["message"])
        else:
            render_result_card(entry["probability"])

chat_input = st.chat_input(
    placeholder="Paste a message or attach a screenshot...",
    accept_file=True,
    file_type=["png", "jpg", "jpeg"],
)

submitted_text = selected_example
uploaded_image = None
uploaded_image_name = None

if chat_input is not None and selected_example is None:
    if isinstance(chat_input, str):
        submitted_text = chat_input
    else:
        submitted_text = chat_input.text
        if chat_input.files:
            uploaded_image = chat_input.files[0].getvalue()
            uploaded_image_name = chat_input.files[0].name

if (submitted_text and submitted_text.strip()) or uploaded_image is not None:
    message_text = submitted_text or ""
    st.session_state["chat_history"].append(
        {
            "role": "user",
            "text": message_text,
            "image": uploaded_image,
            "image_name": uploaded_image_name,
        }
    )

    if not message_text.strip() and uploaded_image is not None:
        extracted_text = extract_text_from_image(uploaded_image)
        reply = (
            f"Image text: {extracted_text}"
            if extracted_text
            else "Image reading is being added. For now, please paste the message text."
        )
        st.session_state["chat_history"].append(
            {"role": "assistant", "kind": "image_info", "message": reply}
        )
    else:
        model, tokenizer, config = load_resources()
        sequence = tokenizer.texts_to_sequences([message_text])
        padded = pad_sequences(
            sequence,
            maxlen=config["max_length"],
            padding=config["padding"],
            truncating=config["truncating"],
        )
        probability = float(model.predict(padded, verbose=0)[0][0])
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "kind": "result",
                "probability": probability,
            }
        )
    st.rerun()

st.caption(
    "Disclaimer: AI predictions may be wrong. Always verify suspicious messages "
    "through official channels."
)
