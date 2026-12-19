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


# 5. Header — portfolio wali black + lime pehchan, ek saaf hero card
st.markdown(
    """
    <style>
    .hero {
        background: #0a0a0a;
        border: 1px solid #2a2a2a;
        border-radius: 20px;
        padding: 2rem 1.8rem 1.6rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero .kicker {
        color: #bfff00;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.1rem;
        line-height: 1.15;
        margin: 0 0 0.6rem 0;
        padding: 0;
    }
    .hero p {
        color: #c9c9c9;
        font-size: 1rem;
        line-height: 1.55;
        margin: 0 0 1.1rem 0;
    }
    .hero .pills span {
        display: inline-block;
        border: 1px solid #3a3a3a;
        border-radius: 999px;
        color: #e8e8e8;
        font-size: 0.82rem;
        padding: 0.28rem 0.75rem;
        margin: 0 0.4rem 0.4rem 0;
    }
    .hero .pills b { color: #bfff00; }
    </style>
    <div class="hero">
        <div class="kicker">Machine learning demo</div>
        <h1>Will this customer leave?</h1>
        <p>Pick a ready-made example or change a few simple details below.
        The model instantly shows the chance that a telecom customer
        cancels their service.</p>
        <div class="pills">
            <span><b>7,043</b> customers studied</span>
            <span><b>80.62%</b> accuracy</span>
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
st.caption("Tap an example to load it, then scroll down for the result.")

st.divider()

# 7. Sirf 6 main sawal — baaki sab Advanced me chhupa hai
st.subheader("Customer details")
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
                                   ["No", "Yes", "No internet service"], key="OnlineSecurity")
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

# 11. Result — ek bada number, ek saaf line
st.subheader("Result")
st.metric("Chance this customer leaves", f"{churn_prob * 100:.0f}%")
st.progress(min(max(churn_prob, 0.0), 1.0))
if is_high_risk:
    st.error("🔴 **High risk** — this customer may leave soon. "
             "A discount or a support call could help keep them.")
else:
    st.success("🟢 **Low risk** — this customer looks happy and likely to stay.")

# 12. Kyun? — simple shabdon me wajah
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
    st.write("**Why?**")
    for reason in reasons:
        st.write(f"- {reason}")

# 13. Model ki technical detail sabse neeche, band expander me
with st.expander("About this model (for technical readers)"):
    st.write("- **Model:** Tuned Logistic Regression, trained on 7,043 Telco customers")
    st.write("- **Accuracy:** 80.62% · **ROC-AUC:** 0.8449")
    st.write("- **Recall at 0.35 cutoff:** 71.39% — it catches about 7 out of 10 "
             "customers who actually leave")
    st.write("- Pipeline: ColumnTransformer (scaling + encoding) → Logistic Regression, "
             "no data leakage")
    st.caption("Built by Soban Ahmad during his Machine Learning internship at SaiKet Systems.")
