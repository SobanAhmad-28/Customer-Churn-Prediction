# Customer Churn Analysis and Prediction

**Author:** Soban Ahmad — Machine Learning Intern, SaiKet Systems (30 November – 30 December 2026)

**🚀 Live Demo:** [soban-customer-churn-prediction.streamlit.app](https://soban-customer-churn-prediction.streamlit.app/) — try the interactive Streamlit app in your browser, no installation needed.

An end-to-end, beginner-friendly machine learning project that cleans and analyzes telecommunications customer data, builds a leak-free `ColumnTransformer` preprocessing pipeline, tunes top classification models with `GridSearchCV`, evaluates threshold trade-offs on an untouched test set, and explains key churn drivers.

## Project Overview

Customer churn is a critical business metric for subscription-based telecom companies. This project explores customer behavior, tests four classification algorithms fairly using cross-validation, selects the strongest practical pipeline (**Logistic Regression Tuned**), and exports a reusable `.pkl` model for instant inference via `predict.py`.

- **Dataset:** [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample dataset)
- **Records:** `7,043` (`5,174` Non-Churn vs `1,869` Churn — `26.54%` churn rate)
- **Input Features:** `19` raw customer attributes (`customerID` dropped)
- **Target:** `Churn` (`No = 0`, `Yes = 1` via `LabelEncoder`)
- **Primary End-to-End Notebook:** [`Notebooks/Customer_Churn_Analysis-ML-Project.ipynb`](Notebooks/Customer_Churn_Analysis-ML-Project.ipynb)
- **Saved Production Pipeline:** [`Models/Customer_Churn_Analysis-ML-Project.pkl`](Models/Customer_Churn_Analysis-ML-Project.pkl)
- **Final Operating Threshold:** `0.35` (used by `predict.py`; selected for higher churn recall — see Model Performance)

## Objectives

- Perform thorough data understanding, whitespace stripping, and domain-safe cleaning (`TotalCharges` numeric conversion with `11` zero-tenure blanks filled with `0`).
- Visualize churn patterns across categorical and numerical features, and inspect feature skewness/normality.
- Build a zero-leakage `80/20` stratified train-test split (`5,634` train / `1,409` test) and preprocess features cleanly inside `ColumnTransformer`.
- Compare `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, and `GradientBoostingClassifier` using 5-fold Stratified Cross-Validation (both default and `class_weight='balanced'`).
- Tune the top 3 models (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`) via `3-Fold GridSearchCV` (`scoring='roc_auc'`) and re-compare via `5-Fold CV`.
- Evaluate all 3 tuned models once on the untouched test set (`X_test`), run threshold tuning (`0.50` vs `0.35`), extract `+ / -` churn drivers, and save the final pipeline using `joblib`.

## Repository Structure

```text
Customer-Churn-Prediction/
│
├── Data/
│   └── Raw/
│       └── Telco-Customer-Churn.csv           # Not tracked in git (see How to Run)
│
├── Notebooks/
│   └── Customer_Churn_Analysis-ML-Project.ipynb  # Complete end-to-end ML notebook
│
├── Models/
│   └── Customer_Churn_Analysis-ML-Project.pkl           # Final Logistic Regression pipeline (used by predict.py)
│
├── Reports/
│   └── Customer_Churn_Analysis_Report.pdf
│
├── .streamlit/
│   └── config.toml                              # Streamlit clean light theme
│
├── app.py                                       # Interactive Streamlit web demo
├── predict.py
├── requirements.txt
└── README.md
```

## Tech Stack

- Python (`3.14.6`, tested environment — see `requirements.txt` for pinned versions)
- pandas & NumPy
- Matplotlib & Seaborn
- scikit-learn, SciPy & joblib
- Streamlit
- Jupyter Notebook

## Methodology (`Customer_Churn_Analysis-ML-Project.ipynb`)

1. **Data Cleaning:** Converted `TotalCharges` to numeric, filled `11` zero-tenure blanks with `0`, dropped `customerID`, and encoded `Churn` (`No = 0`, `Yes = 1`).
2. **EDA & Normality Check:** Plotted categorical churn counts, numerical histograms/boxplots, correlation heatmap, and skewness checks (`TotalCharges` skew reduced from `0.949` to `-0.147` after Yeo-Johnson transformation).
3. **Train-Test Split & `ColumnTransformer`:** Split data `80/20` stratified (`random_state=42`). Applied `PowerTransformer(method='yeo-johnson')` on `TotalCharges`, `StandardScaler` on `tenure` & `MonthlyCharges`, `OrdinalEncoder` on `Contract`, `OneHotEncoder(drop='first')` on 14 nominal columns, and passed through `SeniorCitizen` (`29` total features).
4. **Baseline & Imbalance Check:** Compared `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, and `GradientBoostingClassifier` on `5-Fold CV` at default settings and with `class_weight='balanced'`.
5. **Hyperparameter Tuning (`GridSearchCV`):** Tuned top 3 models cleanly on `X_train` only (`scoring='roc_auc'`), then compared winners on `5-Fold CV`.
6. **Untouched Test Set Comparison:** Evaluated all 3 tuned pipelines once on `X_test` (`1,409` customers) with barplots, ROC curves, and Confusion Matrices.
7. **Final Model Selection & Threshold Tuning:** Picked **`Logistic Regression (Tuned)`** (`C=10, class_weight=None`) for its #1 Accuracy (`80.62%` at the default `0.50` threshold), #1 Precision (`66.78%`), strong ROC-AUC (`0.8449`), zero overfitting (`Train 81.00%` vs `Test 80.62%`), and clean interpretability. The **final operating threshold is `0.35`**, because missing a churn customer costs more than a false alarm: at `0.35` the model reaches **71.39% churn recall** and **62.90% F1** on the test set. `predict.py` uses this same `0.35` threshold.
8. **Model Export & Inference:** Extracted `+ / -` linear coefficients and saved the end-to-end `Pipeline` (`preprocessor` + tuned `LogisticRegression`) to `Models/Customer_Churn_Analysis-ML-Project.pkl`.

## Model Performance (`Customer_Churn_Analysis-ML-Project.ipynb`)

### 1. Tuned Models — 5-Fold Cross-Validation (`X_train = 5,634`)

| Model | Train Accuracy | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Tuned)** | 0.8100 | **0.8078** | **0.6745** | 0.5338 | 0.5953 | **0.8498** |
| Gradient Boosting (Tuned) | 0.8169 | 0.8048 | 0.6697 | 0.5237 | 0.5874 | 0.8489 |
| Random Forest (Tuned) | 0.7946 | 0.7584 | 0.5308 | **0.7813** | **0.6320** | 0.8477 |

### 2. Untouched Test Set Comparison (`X_test = 1,409`, default threshold `0.50`)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Highlight |
|---|---:|---:|---:|---:|---:|---|
| **Logistic Regression (Tuned)** | **0.8062** | **0.6678** | 0.5374 | 0.5956 | 0.8449 | Best Accuracy & Precision (Final Pick) |
| Gradient Boosting (Tuned) | 0.7991 | 0.6619 | 0.4973 | 0.5679 | **0.8452** | Best ROC-AUC |
| Random Forest (Tuned) | 0.7573 | 0.5284 | **0.7968** | **0.6354** | 0.8433 | Best Recall & F1 |

### 3. Final Model Threshold Tuning (`Logistic Regression Tuned`)

| Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Best Use Case |
|---|---:|---:|---:|---:|---:|---|
| `0.50` (Default) | **0.8062** | **0.6678** | 0.5374 | 0.5956 | 0.8449 | Fewer false alarms |
| **`0.35` (Selected — High Recall)** | 0.7764 | 0.5621 | **0.7139** | **0.6290** | 0.8449 | Proactive churn retention |

**Final reported performance (selected operating point, threshold `0.35`):** Accuracy **77.64%**, Precision **56.21%**, Churn Recall **71.39%**, F1 **62.90%**, ROC-AUC **0.8449**.

## Top Churn Drivers (`Logistic Regression Tuned`)

- **Increases Churn Risk (`+` Coefficients):**
  - `InternetService_Fiber optic`: `+2.4511`
  - `StreamingMovies_Yes`: `+0.9432`
  - `StreamingTV_Yes`: `+0.9340`
  - `MultipleLines_Yes`: `+0.7096`
  - `PaperlessBilling_Yes`: `+0.3761`
  - `DeviceProtection_Yes`: `+0.3509`
  - `PaymentMethod_Electronic check`: `+0.3371`
- **Reduces Churn Risk (`-` Coefficients):**
  - `TotalCharges`: `-1.2488`
  - `Contract` (Longer term): `-0.8436`
  - `PhoneService_Yes`: `-0.6699`
  - `InternetService_No` / No-internet add-ons: `-0.3550`
  - *(Note: `MonthlyCharges` shows `-1.4671` in multivariate fit due to collinearity with `Fiber optic`, streaming add-ons, and `TotalCharges`.)*

## How to Run

### 1. Launch Interactive Web App (`app.py`)

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Quick Sample Prediction (Using Saved Model)

```bash
python predict.py
```

### 2. Run the Full Notebook from Scratch

The raw CSV is excluded by `.gitignore`. Download the dataset from [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), unzip it, rename `WA_Fn-UseC_-Telco-Customer-Churn.csv` to `Telco-Customer-Churn.csv`, and place it at:

`Data/Raw/Telco-Customer-Churn.csv`

Then launch Jupyter and run [`Notebooks/Customer_Churn_Analysis-ML-Project.ipynb`](Notebooks/Customer_Churn_Analysis-ML-Project.ipynb) top-to-bottom:

```bash
jupyter notebook Notebooks/Customer_Churn_Analysis-ML-Project.ipynb
```

## Limitations

- The dataset is observational; associations do not establish causation.
- The `11` missing `TotalCharges` values for zero-tenure customers were filled with `0` based on a domain assumption.
- Model performance may vary on new customers, other providers, or future time periods.
- Retention campaign ROI, customer lifetime value, and A/B test outcomes were not present in the dataset.

## Report

See [`Reports/Customer_Churn_Analysis_Report.pdf`](Reports/Customer_Churn_Analysis_Report.pdf) for the full analysis and evaluation report.

## Disclaimer

This project is an analytical and educational case study. The churn model is a decision-support tool and should not be used as the sole basis for customer treatment or automated retention decisions.
