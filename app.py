import streamlit as st
import joblib

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------

try:
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except Exception:
    st.error("Unable to load model files. Please ensure sentiment_model.pkl and vectorizer.pkl exist in the project folder.")
    st.stop()

# -----------------------------
# Custom CSS
# -----------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #0b1220;
        color: #e2e8f0;
    }

    .block-container {
        padding-top: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1200px;
    }

    .metric-card {
        border-radius: 24px;
        padding: 30px;
        color: white;
        box-shadow: 0 20px 60px rgba(15, 23, 42, 0.25);
        min-height: 150px;
    }

    .metric-card h4 {
        margin: 0 0 0.75rem 0;
        font-size: 18px;
        color: #cbd5e1;
    }

    .metric-card h1 {
        margin: 0;
        font-size: 46px;
        line-height: 1;
    }

    .result-card {
        border-radius: 22px;
        padding: 24px;
        color: white;
        margin-top: 1.25rem;
    }

    textarea,
    input {
        background: #111827 !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
    }

    label {
        color: #f8fafc !important;
    }

    button {
        background: #2563eb !important;
        color: white !important;
        border: 1px solid #2563eb !important;
    }

    button:hover {
        background: #1d4ed8 !important;
    }

    .sidebar .stButton button {
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Page Header
# -----------------------------

st.markdown(
    """
    <div style="padding:28px; border-radius:24px; background: linear-gradient(135deg, #1e40af, #4338ca); margin-bottom: 24px;">
        <h1 style="color:white; margin-bottom:0.5rem;">AI Sentiment Analyzer</h1>
        <p style="color:#cbd5e1; font-size:18px; margin-top:0; max-width:760px;">
            Convert text into sentiment insights with a modern dashboard experience.
            Powered by Scikit-Learn and TF-IDF vectorization.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Metrics
# -----------------------------

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        """
        <div class="metric-card" style="background: linear-gradient(135deg, #0f172a, #2563eb);">
            <h4>Model Accuracy</h4>
            <h1>74.93%</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="metric-card" style="background: linear-gradient(135deg, #0f172a, #7c3aed);">
            <h4>Training Tweets</h4>
            <h1>50,000</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# -----------------------------
# Main Input
# -----------------------------

# Blue header above the textarea to match the button style
st.markdown(
    """
    <div class="input-header" style="background: #2563EB; color: white; padding: 10px 14px; border-radius: 8px; display:inline-block; margin-bottom:8px;">
        Enter text for sentiment analysis
    </div>
    """,
    unsafe_allow_html=True,
)

text = st.text_area(
    "",
    height=200,
    placeholder="Type a review, tweet, comment, or feedback...",
)

# Place the analyze button below the textarea for clearer layout
analyze = st.button("Analyze sentiment")

if analyze:
    if text.strip():
        text_vec = vectorizer.transform([text])
        prediction = model.predict(text_vec)[0]
        confidence = max(model.predict_proba(text_vec)[0]) * 100

        if prediction == "positive":
            bg = "#14532D"
            emoji = "😊"
            label = "POSITIVE SENTIMENT"
        else:
            bg = "#7F1D1D"
            emoji = "😞"
            label = "NEGATIVE SENTIMENT"

        st.markdown(
            """
            <div class="result-card" style="background: {bg};">
                <div style="display:flex; align-items:center; justify-content:center; gap:12px;">
                    <span style="font-size:28px;">{emoji}</span>
                    <div>
                        <h2 style="margin:0; letter-spacing:0.03em;">{label}</h2>
                    </div>
                </div>
            </div>
            """.format(bg=bg, emoji=emoji, label=label),
            unsafe_allow_html=True,
        )

        st.write(f"**Confidence score:** {confidence:.2f}%")
        st.progress(int(confidence))
    else:
        st.warning("Please enter some text for analysis.")

# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:
    st.title("About Project")
    st.write("AI-powered sentiment analysis built with Streamlit and Scikit-Learn.")
    st.markdown(
        """
        **Technologies Used**
        - Python
        - Scikit-Learn
        - TF-IDF Vectorizer
        - Logistic Regression
        - Streamlit

        **Dataset**
        - Sentiment140
        - 50,000 Tweets
        """
    )
    st.markdown("---")
    st.subheader("Example Inputs")
    st.success("I absolutely love this product. Amazing experience!")
    st.error("This is the worst experience I have ever had.")

# -----------------------------
# Footer
# -----------------------------

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8; margin-top:36px; font-size:13px;">
        Built with Python • Scikit-Learn • Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
