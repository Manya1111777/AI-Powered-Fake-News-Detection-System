import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Medium Soft Gradient Background */
.stApp {
    background: linear-gradient(135deg, #a8edea, #fed6e3);
}

/* Semi-glass Card */
.main-card {
    background: rgba(255, 255, 255, 0.85);
    padding: 35px;
    border-radius: 20px;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.1);
}

/* Title */
h1 {
    text-align: center;
    color: #0f172a;
    font-weight: bold;
}

/* Text */
.stMarkdown, label {
    color: #1e293b !important;
    font-size: 16px;
}

/* Button */
div.stButton > button {
    background: linear-gradient(45deg, #00b4db, #0083b0);
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size: 17px;
    border: none;
}

/* Footer */
.footer {
    text-align: center;
    color: #0f172a;
    margin-top: 40px;
    font-size: 14px;
    opacity: 0.7;
}

</style>
""", unsafe_allow_html=True)
# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- UI ----------------
st.title("📰 AI-Powered Fake News Detection System")

st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.write("Enter a full news article below to analyze its authenticity using Machine Learning.")

# Input
text_input = st.text_area("Paste News Article Here", height=220)

# Word Counter
cleaned_text = text_input.strip()
word_count = len(cleaned_text.split())
st.write(f"📊 Word Count: {word_count}")

# ---------------- PREDICTION ----------------
if st.button("🔍 Analyze News"):

    if cleaned_text == "":
        st.warning("⚠ Please enter news text before analyzing.")

    elif word_count < 20:
        st.warning("⚠ Minimum 20 words required for reliable prediction.")
        st.info("Short headlines do not provide enough contextual information for accurate classification.")

    else:
        with st.spinner("Analyzing news content..."):
            vectorized_text = vectorizer.transform([cleaned_text])
            prediction = model.predict(vectorized_text)[0]
            probability = model.predict_proba(vectorized_text)[0]
            confidence = np.max(probability) * 100

        st.markdown("---")

        if prediction == 1:
            st.success("✅ This News is Classified as REAL")
        else:
            st.error("🚨 This News is Classified as FAKE")

        st.progress(int(confidence))
        st.info(f"🔎 Model Confidence: {confidence:.2f}%")

        st.markdown("---")
        st.caption("Model: TF-IDF + Logistic Regression | Dataset: Kaggle | Accuracy: 98%")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="footer">Developed as an AI/ML Major Project </div>', unsafe_allow_html=True)