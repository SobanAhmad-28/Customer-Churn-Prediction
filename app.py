# 1. Required libraries import karo
import os
import joblib
import pandas as pd
import streamlit as st

# 2. Page configuration set karo
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="centered",
)


# 3. Saved ML pipeline ko cache ke saath load karo
@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(__file__),
        "Models",
        "Customer_Churn_Analysis-ML-Project.pkl",
    )
    return joblib.load(model_path)


model = load_model()

# 4. Quick demo presets (recruiters 1 click me High vs Low risk test kar sakein)
PRESETS = {
    "New customer, high bill": {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 90.5,
        "TotalCharges": 271.5,
    },
    "Loyal old customer": {
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 65.0,
        "TotalCharges": 3900.0,
    },
}


# Preset change hone par form values update karne ka simple function
def apply_preset():
    selected = st.session_state["preset_name"]
    for key, val in PRESETS[selected].items():
        st.session_state[key] = val


# Pehli baar app khulne par default High-Risk values set karo
if "preset_name" not in st.session_state:
    st.session_state["preset_name"] = "New customer, high bill"
    apply_preset()


# 5. Global style — poora app ek hi black + lime pehchan me
st.markdown(
    """
    <style>
    .block-container { padding-top: 2.2rem; max-width: 880px; }
    header[data-testid="stHeader"] { background: transparent; }
    .stButton > button {
        border-radius: 999px;
        padding: 0.65rem 1rem;
        font-weight: 600;
        border: 1px solid #3a3a3a;
    }
    .stButton > button[kind="primary"] {
        background: #bfff00;
        color: #0a0a0a;
        border: none;
    }
    .stButton > button[kind="primary"]:hover { background: #d4ff4d; color: #0a0a0a; }
    div[data-testid="stExpander"] {
        border: 1px solid #2a2a2a;
        border-radius: 16px;
        background: #111111;
    }
    .hero {
        background: linear-gradient(135deg, #101010 0%, #0a0a0a 55%, #162006 100%);
        border: 1px solid #2a2a2a;
        border-radius: 24px;
        padding: 2.2rem 2rem 1.8rem 2rem;
        margin-bottom: 1.1rem;
    }
    .hero .kicker {
        color: #bfff00; font-size: 0.78rem; font-weight: 700;
        letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 0.7rem;
    }
    .hero h1 { color: #fff; font-size: 2.4rem; line-height: 1.12; margin: 0 0 0.7rem 0; padding: 0; }
    .hero p { color: #c9c9c9; font-size: 1.02rem; line-height: 1.6; margin: 0 0 1.2rem 0; max-width: 560px; }
    .hero .pills span {
        display: inline-block; border: 1px solid #3a3a3a; border-radius: 999px;
        color: #e8e8e8; font-size: 0.83rem; padding: 0.3rem 0.8rem; margin: 0 0.4rem 0.4rem 0;
        background: rgba(255,255,255,0.03);
    }
    .hero .pills b { color: #bfff00; }
    .section-label {
        color: #bfff00; font-size: 0.76rem; font-weight: 700;
        letter-spacing: 0.14em; text-transform: uppercase; margin: 1.6rem 0 0.2rem 0;
    }
    .section-title { color: #fff; font-size: 1.45rem; font-weight: 700; margin: 0 0 0.9rem 0; }
    .result-card {
        border-radius: 24px; padding: 2rem; margin-top: 0.4rem;
        border: 1px solid #2a2a2a; background: #101010;
    }
    .result-card.high { border-color: rgba(255, 82, 82, 0.45); }
    .result-card.low { border-color: rgba(191, 255, 0, 0.45); }
    .result-label { color: #9a9a9a; font-size: 0.85rem; letter-spacing: 0.08em;
        text-transform: uppercase; font-weight: 600; }
    .result-number { font-size: 4.2rem; font-weight: 800; line-height: 1.05; margin: 0.2rem 0; }
    .result-card.high .result-number { color: #ff5252; }
    .result-card.low .result-number { color: #bfff00; }
    .result-verdict { color: #fff; font-size: 1.15rem; font-weight: 700; margin-bottom: 0.3rem; }
    .result-note { color: #c9c9c9; font-size: 0.98rem; line-height: 1.55; margin-bottom: 1.2rem; }
    .gauge { position: relative; height: 12px; border-radius: 999px;
        background: linear-gradient(90deg, #bfff00 0%, #ffd54d 55%, #ff5252 100%); }
    .gauge .marker { position: absolute; top: -5px; width: 4px; height: 22px;
        background: #fff; border-radius: 2px; transform: translateX(-50%); }
    .gauge-scale { display: flex; justify-content: space-between; color: #8a8a8a;
        font-size: 0.78rem; margin-top: 0.45rem; }
    .why-item {
        border: 1px solid #262626; border-left: 3px solid #bfff00;
        border-radius: 12px; background: #111111;
        padding: 0.85rem 1.05rem; margin-bottom: 0.6rem;
        color: #e0e0e0; font-size: 0.97rem; line-height: 1.55;
    }
    .footer { color: #8a8a8a; font-size: 0.88rem; text-align: center;
        margin-top: 2.4rem; line-height: 1.7; }
    .footer a { color: #bfff00; text-decoration: none; }
    </style>
    <div class="hero">
        <div class="kicker">Machine learning demo</div>
        <h1>Will this customer leave?</h1>
        <p>Pick a ready-made example or change a few simple details below.
        The model instantly shows the chance that a telecom customer
        cancels their service.</p>
        <div class="pills">
            <span><b>7,043</b> customers studied</span>
            <span><b>77.64%</b> accuracy</span>
            <span><b>71%</b> of leavers caught</span>
            <span>By <b>Soban Ahmad</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 6. Do ready-made example buttons
btn1, btn2 = st.columns(2)
with btn1:
    if st.button("New customer, high bill", use_container_width=True, type="primary"):
        st.session_state["preset_name"] = "New customer, high bill"
        apply_preset()
        st.rerun()
with btn2:
    if st.button("Loyal old customer", use_container_width=True):
        st.session_state["preset_name"] = "Loyal old customer"
        apply_preset()
        st.rerun()
st.caption("Tap an example to load it. The result below updates on its own.")

# 7. Sirf 6 main sawal — baaki sab Advanced me chhupa hai
st.markdown('<div class="section-label">Step 1</div>'
            '<div class="section-title">Customer details</div>',
            unsafe_allow_html=True)
with st.container(border=True):
    left, right = st.columns(2)
    with left:
        tenure = st.slider("How long with us? (months)", 0, 72, key="tenure",
                           help="0 = just joined, 72 = 6 years")
        contract = st.selectbox("Contract type",
                                ["Month-to-month", "One year", "Two year"], key="Contract",
                                help="Month-to-month customers can leave any time")
        monthly_charges = st.number_input("Monthly bill ($)", 0.0, 200.0, step=1.0,
                                          key="MonthlyCharges")
    with right:
        internet_service = st.selectbox("Internet service",
                                        ["Fiber optic", "DSL", "No"], key="InternetService")
        online_security = st.selectbox("Online security add-on?",
                                       ["No", "Yes", "No internet service"],
                                       key="OnlineSecurity")
        tech_support = st.selectbox("Tech support add-on?",
                                    ["No", "Yes", "No internet service"], key="TechSupport")

# 8. Baaki details Advanced me — beginner ko inki zarurat nahi
with st.expander("Advanced options (optional — you can skip this)"):
    st.caption("These extra details are already filled from the example above. "
               "Change them only if you want.")
    a, b = st.columns(2)
    with a:
        gender = st.selectbox("Gender", ["Female", "Male"], key="gender")
        senior_citizen = st.selectbox("Senior citizen?", ["No", "Yes"], key="SeniorCitizen")
        partner = st.selectbox("Has a partner?", ["No", "Yes"], key="Partner")
        dependents = st.selectbox("Has dependents?", ["No", "Yes"], key="Dependents")
        paperless = st.selectbox("Paperless billing?", ["Yes", "No"], key="PaperlessBilling")
        payment_method = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
            key="PaymentMethod")
    with b:
        phone_service = st.selectbox("Phone service?", ["Yes", "No"], key="PhoneService")
        multiple_lines = st.selectbox("Multiple phone lines?",
                                      ["No", "Yes", "No phone service"], key="MultipleLines")
        online_backup = st.selectbox("Online backup?", ["No", "Yes", "No internet service"],
                                     key="OnlineBackup")
        device_protection = st.selectbox("Device protection?",
                                         ["No", "Yes", "No internet service"],
                                         key="DeviceProtection")
        streaming_tv = st.selectbox("Streaming TV?", ["Yes", "No", "No internet service"],
                                    key="StreamingTV")
        streaming_movies = st.selectbox("Streaming movies?",
                                        ["Yes", "No", "No internet service"],
                                        key="StreamingMovies")
        total_charges = st.number_input("Total paid so far ($)", 0.0, 15000.0, step=10.0,
                                        key="TotalCharges")
    threshold = st.slider("Risk cutoff (advanced)", 0.10, 0.90, 0.35, 0.05,
                          help="Above this chance, we call the customer high risk. "
                               "0.35 is the recommended setting.")

# 9. Dependency rules
if phone_service == "No":
    multiple_lines = "No phone service"
if internet_service == "No":
    online_security = online_backup = device_protection = "No internet service"
    tech_support = streaming_tv = streaming_movies = "No internet service"

# 10. Predict
customer_data = {
    "gender": gender,
    "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": int(tenure),
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment_method,
    "MonthlyCharges": float(monthly_charges),
    "TotalCharges": float(total_charges),
}
churn_prob = float(model.predict_proba(pd.DataFrame([customer_data]))[0, 1])
is_high_risk = churn_prob >= threshold

# 11. Result — ek bada card, ek bada number, ek gauge
st.markdown('<div class="section-label">Step 2</div>'
            '<div class="section-title">Result</div>',
            unsafe_allow_html=True)
if is_high_risk:
    verdict = "High risk — this customer may leave soon"
    note = "A discount, a better plan or a support call could help keep them."
    card_class = "high"
else:
    verdict = "Low risk — this customer looks happy"
    note = "They show the signs of a customer who stays. No action needed."
    card_class = "low"
st.markdown(
    f"""
    <div class="result-card {card_class}">
        <div class="result-label">Chance this customer leaves</div>
        <div class="result-number">{churn_prob * 100:.0f}%</div>
        <div class="result-verdict">{verdict}</div>
        <div class="result-note">{note}</div>
        <div class="gauge"><div class="marker" style="left:{churn_prob * 100:.1f}%"></div></div>
        <div class="gauge-scale"><span>Will stay</span><span>Not sure</span><span>Will leave</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 12. Kyun? — simple shabdon me wajah, card list me
reasons = []
if contract == "Month-to-month":
    reasons.append("Month-to-month contract — they can leave any time, and such "
                   "customers leave the most (about 43 out of 100).")
if tenure <= 10:
    reasons.append("Very new customer — the first few months are when most people leave.")
if internet_service == "Fiber optic":
    reasons.append("Fiber optic plan with a high bill — price is a common reason to leave.")
if payment_method == "Electronic check":
    reasons.append("Pays by electronic check — these customers leave more often "
                   "than autopay customers.")
if internet_service != "No" and (online_security == "No" or tech_support == "No"):
    reasons.append("No security or tech-support add-on — customers with these "
                   "add-ons stay much longer.")
if contract in ("One year", "Two year"):
    reasons.append("Long-term contract — a strong sign the customer will stay.")
if tenure >= 48:
    reasons.append("With us for 4+ years — long-time customers rarely leave.")

if reasons:
    st.markdown('<div class="section-label">Why?</div>'
                '<div class="section-title">What is driving this</div>',
                unsafe_allow_html=True)
    for reason in reasons:
        st.markdown(f'<div class="why-item">{reason}</div>', unsafe_allow_html=True)

# 13. Model ki technical detail sabse neeche, band expander me
with st.expander("About this model (for technical readers)"):
    st.write("- **Model:** Tuned Logistic Regression, trained on 7,043 Telco customers")
    st.write("- **Accuracy at 0.35 cutoff:** 77.64% · **ROC-AUC:** 0.8449 · **F1:** 62.90%")
    st.write("- **Recall at 0.35 cutoff:** 71.39% — it catches about 7 out of 10 "
             "customers who actually leave")
    st.write("- Pipeline: ColumnTransformer (scaling + encoding) → Logistic Regression, "
             "no data leakage")
    st.caption("Built by Soban Ahmad during his Machine Learning internship at SaiKet Systems.")

st.markdown(
    '<div class="footer">Built by <b>Soban Ahmad</b> · '
    '<a href="https://github.com/SobanAhmad-28/Customer-Churn-Prediction">GitHub</a> · '
    '<a href="https://soban-ahmad.is-a.dev/">Portfolio</a></div>',
    unsafe_allow_html=True,
)
