# 1. Import the required libraries and load the saved pipeline.

import os

import joblib

import pandas as pd


model_path = os.path.join(os.path.dirname(__file__), "Models", "Customer_Churn_Analysis-ML-Project.pkl")

model = joblib.load(model_path)


# 2. Create a sample customer record (19 raw features).

sample_customer = {

    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",

    "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",

    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",

    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",

    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",

    "PaymentMethod": "Electronic check", "MonthlyCharges": 90.5, "TotalCharges": 271.5,

}


# 3. Predict the churn probability and apply the selected threshold (0.35).

df_input = pd.DataFrame([sample_customer])

churn_prob = model.predict_proba(df_input)[0, 1]

prediction = "HIGH RISK (Likely to Churn)" if churn_prob >= 0.35 else "LOW RISK (Likely to Stay)"


# 4. Print the result.

print("Model Loaded: Customer_Churn_Analysis-ML-Project.pkl (Logistic Regression Tuned)")

print(f"Predicted Churn Probability: {churn_prob * 100:.2f}%")

print(f"Prediction (Threshold 0.35): {prediction}")
