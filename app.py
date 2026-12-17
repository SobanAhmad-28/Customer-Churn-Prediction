# 1. Required libraries import karo
import os
import joblib
import pandas as pd
import streamlit as st

# 2. Page configuration set karo
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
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
    "High-Risk Sample (from predict.py)": {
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
    "Loyal Two-Year Customer (Low Risk)": {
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
    st.session_state["preset_name"] = "High-Risk Sample (from predict.py)"
    apply_preset()

# 5. Sidebar: Threshold setting aur verified model summary
st.sidebar.header("Model Settings")
threshold = st.sidebar.slider(
    "Churn Risk Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05,
    help="Default 0.35 catches 71.39% churners vs 53.74% at 0.50.",
)
st.sidebar.caption("Recommended: **0.35** (Proactive Retention) · Standard: **0.50**")

st.sidebar.divider()
st.sidebar.subheader("Verified Model Metrics")
st.sidebar.write("**Model:** Logistic Regression (Tuned)")
st.sidebar.write("**Test Accuracy (0.50):** 80.62%")
st.sidebar.write("**Test ROC-AUC:** 0.8449")
st.sidebar.write("**Test Recall (0.35):** 71.39% (+66 caught)")
st.sidebar.write("**Dataset:** 7,043 Telco Customers")

# 6. Main Header aur Quick Preset selector
st.title("Customer Churn Prediction")
st.write(
    "Predict telecom customer churn risk using our leak-free **ColumnTransformer + Logistic Regression** pipeline."
)

st.selectbox(
    "Load Quick Customer Profile (ya neeche custom values edit karein):",
    options=list(PRESETS.keys()),
    key="preset_name",
    on_change=apply_preset,
)

# 7. Customer Input Form (3 clean columns me 19 features)
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1. Account & Demographics")
    gender = st.selectbox("Gender", ["Female", "Male"], key="gender")
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"], key="SeniorCitizen")
    partner = st.selectbox("Partner", ["No", "Yes"], key="Partner")
    dependents = st.selectbox("Dependents", ["No", "Yes"], key="Dependents")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="Contract")
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"], key="PaperlessBilling")
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        key="PaymentMethod",
    )

with col2:
    st.subheader("2. Telecom Services")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"], key="PhoneService")
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], key="MultipleLines")
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], key="InternetService")
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], key="OnlineSecurity")
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], key="OnlineBackup")
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], key="DeviceProtection")
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], key="TechSupport")
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"], key="StreamingTV")
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"], key="StreamingMovies")

with col3:
    st.subheader("3. Tenure & Billing")
    tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, key="tenure")
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        step=1.0,
        key="MonthlyCharges",
    )
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=15000.0,
        step=10.0,
        key="TotalCharges",
    )

# 8. Phone/Internet dependency rules cleanly enforce karo
if phone_service == "No":
    multiple_lines = "No phone service"

if internet_service == "No":
    online_security = "No internet service"
    online_backup = "No internet service"
    device_protection = "No internet service"
    tech_support = "No internet service"
    streaming_tv = "No internet service"
    streaming_movies = "No internet service"

# 9. Input row dictionary banao aur model se predict karo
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

df_input = pd.DataFrame([customer_data])
churn_prob = float(model.predict_proba(df_input)[0, 1])
is_high_risk = churn_prob >= threshold

# 10. Prediction Result aur Business Recommendations dikhao
st.divider()
st.subheader("Prediction Result")

res_col1, res_col2, res_col3 = st.columns(3)
with res_col1:
    st.metric("Churn Probability", f"{churn_prob * 100:.2f}%")
with res_col2:
    st.metric("Decision Cutoff", f"{threshold:.2f}")
with res_col3:
    status_label = "HIGH RISK (Likely to Churn)" if is_high_risk else "LOW RISK (Likely to Stay)"
    st.metric("Risk Classification", "HIGH RISK" if is_high_risk else "LOW RISK")

st.progress(min(max(churn_prob, 0.0), 1.0))

if is_high_risk:
    st.error(f"**{status_label}** — Recommended for proactive retention outreach.")
else:
    st.success(f"**{status_label}** — Customer currently shows stable retention signals.")

# Customer-specific simple retention insights
risk_notes = []
if contract == "Month-to-month":
    risk_notes.append("Month-to-month contract has the highest churn rate (42.71%) — offer a 1-year discount upgrade.")
if internet_service == "Fiber optic":
    risk_notes.append("Fiber optic is the strongest positive churn driver (+2.45 coef) — bundle OnlineSecurity or TechSupport.")
if payment_method == "Electronic check":
    risk_notes.append("Electronic check users churn at 45.29% — incentivize switching to Credit Card / Bank autopay.")
if internet_service != "No" and (online_security == "No" or tech_support == "No"):
    risk_notes.append("Missing OnlineSecurity / TechSupport raises churn (~41.7% vs ~15% with add-ons).")
if tenure <= 10:
    risk_notes.append("Early-tenure customer (<= 10 months) — prioritize onboarding check-in calls.")

with st.expander("Customer Retention Insights & Model Notes", expanded=True):
    if risk_notes:
        for note in risk_notes:
            st.write(f"- {note}")
    else:
        st.write("- Customer holds strong retention factors (long-term contract / add-ons / autopay).")
    st.caption(
        "Model Pipeline: Yeo-Johnson PowerTransformer (TotalCharges) + StandardScaler + OrdinalEncoder + OneHotEncoder -> Tuned Logistic Regression."
    )
