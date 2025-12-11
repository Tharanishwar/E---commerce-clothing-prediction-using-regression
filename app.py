import streamlit as st
import numpy as np
import pickle

# ---------- BASIC PAGE SETUP ----------
st.set_page_config(
    page_title="Clothify Spending Predictor",
    page_icon="🛍️",
    layout="centered"
)

# Custom CSS for colorful fashion-style theme
st.markdown(
    """
    <style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #ffdee9 0%, #b5fffc 100%);
        font-family: "Poppins", sans-serif;
    }
    /* Top title card */
    .brand-header {
        padding: 1.2rem 1.5rem;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.90);
        box-shadow: 0 10px 30px rgba(0,0,0,0.12);
        border: 2px solid #ff6fb5;
    }
    .brand-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: #ff3c88;
        text-transform: uppercase;
    }
    .brand-subtitle {
        font-size: 0.95rem;
        color: #555;
    }
    /* Section cards */
    .card {
        padding: 1.2rem 1.5rem;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.95);
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        border: 1px solid #ffe0f0;
    }
    /* Input labels */
    label, .stNumberInput label {
        font-weight: 600 !important;
        color: #ff3c88 !important;
    }
    /* Number input boxes */
    input[type="number"] {
        border-radius: 999px !important;
        border: 2px solid #ffd1e8 !important;
    }
    /* Predict button */
    div.stButton > button {
        background: linear-gradient(90deg, #ff6fb5, #ffc75f);
        color: white;
        border-radius: 999px;
        border: none;
        padding: 0.6rem 2.5rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        box-shadow: 0 6px 18px rgba(0,0,0,0.18);
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 26px rgba(0,0,0,0.22);
    }
    /* Prediction pill */
    .prediction-pill {
        padding: 0.8rem 1.2rem;
        border-radius: 999px;
        background: #ffffff;
        border: 2px solid #ff6fb5;
        color: #ff3c88;
        font-weight: 700;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- LOAD MODEL ----------
MODEL_PATH = "ecommerce.pkl"
with open(MODEL_PATH, "rb") as f:
    mlr = pickle.load(f)

feature_names = [
    "Avg. Session Length",
    "Time on App",
    "Time on Website",
    "Length of Membership",
]

# ---------- HEADER ----------
st.markdown(
    """
    <div class="brand-header">
        <div class="brand-title">Clothify Spend Predictor</div>
        <div class="brand-subtitle">
            Predict yearly spending of your fashion customers using session & membership behavior.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")  # spacer

# ---------- INPUT SECTION ----------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### Customer behavior inputs")

    col1, col2 = st.columns(2)

    with col1:
        avg_session_length = st.number_input(
            "Avg. Session Length (minutes)",
            min_value=0.0,
            step=0.1,
            value=33.0,
        )
        time_on_website = st.number_input(
            "Time on Website (minutes)",
            min_value=0.0,
            step=0.1,
            value=37.0,
        )

    with col2:
        time_on_app = st.number_input(
            "Time on App (minutes)",
            min_value=0.0,
            step=0.1,
            value=12.0,
        )
        length_of_membership = st.number_input(
            "Length of Membership (years)",
            min_value=0.0,
            step=0.1,
            value=3.5,
        )

    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------- PREDICTION ----------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### Predicted yearly spend")

    if st.button("Predict spend"):
        X = np.array([[avg_session_length,
                       time_on_app,
                       time_on_website,
                       length_of_membership]])
        y_pred = mlr.predict(X)[0]
        st.markdown(
            f'<div class="prediction-pill">Estimated yearly amount spent: '
            f'<span style="font-size:1.3rem;">₹ {y_pred:,.2f}</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("Fill the fields above and click **Predict spend**.")

    st.markdown("</div>", unsafe_allow_html=True)
