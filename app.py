# ============================================================
# app.py — Cyberbullying Detection using DistilBERT
# ============================================================

import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# ============================================================
# 1️⃣ Page setup
# ============================================================
st.set_page_config(page_title="Cyberbullying Detection", layout="centered")
st.title("🤖 Cyberbullying Detection System")
st.markdown("This app uses a fine-tuned **DistilBERT** model to classify tweets as **Cyberbullying** or **Not Cyberbullying**.")

# ============================================================
# 2️⃣ Load model and tokenizer (cached to avoid reloading)
# ============================================================
@st.cache_resource
def load_model():
    model_path = r"d:\ML Projects\CyberBullying Detection System\distilbert_saved_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

# ============================================================
# 3️⃣ Prediction function
# ============================================================
def predict(text):
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()

    label_map = {0: "Not Cyberbullying", 1: "Cyberbullying"}
    return label_map[pred_class], confidence, probs[0].cpu().numpy()

# ============================================================
# 4️⃣ User interface
# ============================================================
st.write("---")
user_input = st.text_area("✏️ Enter a tweet or comment:", placeholder="Type something here...", height=100)

if st.button("Analyze"):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing... please wait."):
            label, confidence, probs = predict(user_input)

        st.success(f"**Prediction:** {label}")
        st.write(f"**Confidence:** {confidence*100:.2f}%")

        st.progress(int(confidence*100))

        st.write("### Probabilities:")
        st.json({
            "Cyberbullying": f"{probs[1]*100:.2f}%",
            "Not Cyberbullying": f"{probs[0]*100:.2f}%"
        })

st.write("---")
st.markdown("Built with ❤️ using **DistilBERT** and **Streamlit**.")
