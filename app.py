import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from urllib.parse import urlparse

# =========================
# CONFIG PAGE
# =========================
st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="centered"
)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("model/model_phishing.pkl")
fitur_terpilih = joblib.load("model/fitur_terpilih.pkl")

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    background-color: #0E1117;
    color: white;
}

.main-title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: white;
    margin-bottom: 5px;
}

.sub-title {
    text-align: center;
    color: #9CA3AF;
    margin-bottom: 30px;
}

.stTextInput > div > div > input {
    background-color: #1F2937;
    color: white;
    border: 2px solid #6C63FF;
    border-radius: 15px;
    padding: 15px;
    font-size: 16px;
}

.stButton button {
    width: 100%;
    background: linear-gradient(to right, #6C63FF, #8E2DE2);
    color: white;
    border: none;
    border-radius: 15px;
    height: 55px;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton button:hover {
    transform: scale(1.02);
    background: linear-gradient(to right, #8E2DE2, #6C63FF);
}

.result-box-safe {
    background-color: #052e16;
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: #4ade80;
    font-size: 30px;
    font-weight: bold;
    border: 2px solid #4ade80;
}

.result-box-phishing {
    background-color: #450a0a;
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: #f87171;
    font-size: 30px;
    font-weight: bold;
    border: 2px solid #f87171;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 50px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(url):

    parsed = urlparse(url)

    hostname = parsed.netloc
    path = parsed.path

    features = {
        'length_url': len(url),
        'length_hostname': len(hostname),
        'ip': 1 if re.match(r'^\d+\.\d+\.\d+\.\d+$', hostname) else 0,
        'nb_dots': url.count('.'),
        'nb_hyphens': url.count('-'),
        'nb_at': url.count('@'),
        'nb_qm': url.count('?'),
        'nb_and': url.count('&'),
        'nb_or': url.count('or'),
        'nb_eq': url.count('='),
        'nb_underscore': url.count('_'),
        'nb_tilde': url.count('~'),
        'nb_percent': url.count('%'),
        'nb_slash': url.count('/'),
        'nb_star': url.count('*'),
        'nb_colon': url.count(':'),
        'nb_comma': url.count(','),
        'nb_semicolumn': url.count(';'),
        'nb_dollar': url.count('$'),
        'nb_space': url.count(' '),
        'nb_www': url.count('www'),
        'nb_com': url.count('.com'),
        'nb_dslash': url.count('//'),
        'http_in_path': 1 if 'http' in path else 0,
        'https_token': 1 if 'https' in path else 0,
        'ratio_digits_url': sum(c.isdigit() for c in url) / max(len(url),1),
        'ratio_digits_host': sum(c.isdigit() for c in hostname) / max(len(hostname),1),
        'nb_subdomains': hostname.count('.'),
        'prefix_suffix': 1 if '-' in hostname else 0,
    }

    return pd.DataFrame([features])

# =========================
# HEADER
# =========================
st.markdown("""
<div class="main-title">
🛡️ Phishing URL Detector
</div>

<div class="sub-title">
AI Detection System using Machine Learning XGBoost
</div>
""", unsafe_allow_html=True)

# =========================
# INPUT
# =========================
url = st.text_input(
    "🔗 Masukkan URL Website",
    placeholder="https://example.com"
)

# =========================
# BUTTON
# =========================
if st.button("🔍 DETEKSI SEKARANG"):

    if url == "":
        st.warning("⚠️ Masukkan URL terlebih dahulu.")
    
    else:

        try:

            # Extract feature
            data = extract_features(url)

            # Samakan fitur dengan model
            for col in fitur_terpilih:
                if col not in data.columns:
                    data[col] = 0

            data = data[fitur_terpilih]

            # Predict
            pred = model.predict(data)[0]
            proba = model.predict_proba(data)[0]

            phishing_score = proba[1] * 100
            legit_score = proba[0] * 100

            st.divider()

            # RESULT
            if pred == 1:

                st.markdown(f"""
                <div class="result-box-phishing">
                🚨 PHISHING WEBSITE
                <br><br>
                Confidence: {phishing_score:.2f}%
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="result-box-safe">
                ✅ SAFE WEBSITE
                <br><br>
                Confidence: {legit_score:.2f}%
                </div>
                """, unsafe_allow_html=True)

            # SCORE
            st.subheader("📊 Probability Score")

            st.progress(int(max(phishing_score, legit_score)))

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Safe", f"{legit_score:.2f}%")

            with col2:
                st.metric("Phishing", f"{phishing_score:.2f}%")

        except Exception as e:
            st.error(f"Terjadi error: {e}")

# =========================
# FOOTER
# =========================
st.markdown("""
<div class="footer">
Made with ❤️ using Streamlit & XGBoost
</div>
""", unsafe_allow_html=True)
