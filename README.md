# Customer Churn Analysis and Prediction

An end-to-end machine learning project that analyzes customer churn in a
telecommunications dataset, compares classification models, evaluates
churn-risk predictions, and translates findings into business
recommendations.

## Project Overview

Customer churn is a key business problem for subscription-based
services. This project explores customer and service characteristics
associated with churn and builds machine learning models to help
identify customers who may be at risk of leaving.

**Dataset:** Telco Customer Churn\
**Records:** 7,043\
**Input features:** 19\
**Target:** `Churn` (`No = 0`, `Yes = 1`)\
**Overall churn rate:** 26.54%

## Objectives

-   Understand customer churn patterns through exploratory data
    analysis.
-   Clean and prepare data for machine learning.
-   Investigate feature relevance using statistical and model-based
    methods.
-   Compare Logistic Regression, Decision Tree, Random Forest, and
    Gradient Boosting.
-   Tune promising models and evaluate them using appropriate
    classification metrics.
-   Explore classification threshold trade-offs.
-   Translate findings into practical retention recommendations.

## Repository Structure

``` text
Customer-Churn-Prediction/
|
├──Assignment/
│   └── SKS Machine Learning Task.pdf
|
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv
│   └── processed/
│       └── telco_churn_cleaned.csv
│
├── notebooks/
│   ├── 00_Data_Understanding_EDA.ipynb
│   ├── 01_Data_Preparation.ipynb
│   ├── 02_Train_Test_Split.ipynb
│   ├── 03_Feature_Selection.ipynb
│   ├── 04_Model_Selection.ipynb
│   ├── 05_Model_Training.ipynb
│   ├── 06_Model_Evaluation.ipynb
│   └── 07_Business_Insights.ipynb
│
├── models/
|   ├── gradient_boosting_model.pkl
|   └── logistic_regression_model.pkl
|
├── reports/
│   └── Customer_Churn_Analysis_Report.pdf
│
├── README.md
└── requirements.txt
```

## Tech Stack

-   Python
-   pandas and NumPy
-   Matplotlib and Seaborn
-   scikit-learn
-   Jupyter Notebook

## Methodology

1.  **Data understanding and EDA:** examined dataset structure, target
    distribution, numerical features, categorical segments, and churn
    patterns.
2.  **Data preparation:** removed whitespace inconsistencies, converted
    `TotalCharges` to numeric, handled 11 zero-tenure records with
    missing `TotalCharges`, encoded the target, and excluded
    `customerID`.
3.  **Train-test split:** used an 80/20 stratified split with
    `random_state=42`.
4.  **Feature analysis:** applied Pearson correlation, Chi-square tests,
    Cramér's V, mutual information, Random Forest impurity importance,
    and permutation importance.
5.  **Model comparison:** compared Logistic Regression, Decision Tree,
    Random Forest, and Gradient Boosting.
6.  **Hyperparameter tuning:** used cross-validation to tune the
    promising models.
7.  **Threshold analysis:** compared probability thresholds using
    out-of-fold predictions from the training data.
8.  **Business analysis:** identified higher-churn segments and
    developed retention hypotheses.

## Model Performance

### Initial model comparison

  Model                   Accuracy   Precision   Recall   F1-score   ROC-AUC
  --------------------- ---------- ----------- -------- ---------- ---------
  Gradient Boosting         0.8027      0.6655   0.5160     0.5813    0.8433
  Logistic Regression       0.7381      0.5043   0.7834     0.6136    0.8415
  Random Forest             0.7509      0.5216   0.7433     0.6130    0.8376
  Decision Tree             0.7544      0.5260   0.7567     0.6206    0.8318

### Final test performance at selected thresholds

Thresholds were selected using training-set out-of-fold predictions. The
following metrics are from the independent test set.

  --------------------------------------------------------------------------------
  Model          Threshold   Accuracy   Precision     Recall   F1-score    ROC-AUC
  ------------ ----------- ---------- ----------- ---------- ---------- ----------
  Gradient            0.35     0.7807      0.5690     0.7166     0.6343     0.8453
  Boosting                                                              

  Logistic            0.55     0.7509      0.5214     0.7487     0.6147     0.8408
  Regression                                                            
  --------------------------------------------------------------------------------

**Interpretation:** Gradient Boosting achieved the higher test
Precision, F1-score, and ROC-AUC. Logistic Regression achieved higher
test Recall, identifying more of the actual churn customers, but also
generated more false positives. The preferred operating point depends on
retention campaign capacity and the relative costs of missed churners
and unnecessary outreach.

The tuned Gradient Boosting model achieved a best cross-validation
ROC-AUC of **0.8499**. Tuned Logistic Regression achieved **0.8462**.

## Key Business Insights

-   **Contract:** Month-to-month customers had a 42.71% churn rate,
    compared with 2.83% for two-year contract customers.
-   **Payment method:** Electronic check users had a 45.29% churn rate.
-   **Internet service:** Fiber optic customers had a 41.89% churn rate.
-   **Additional services:** Customers without Online Security or Tech
    Support had churn rates of 41.77% and 41.64%, respectively.
-   **Customer lifecycle:** Churned customers had a median tenure of 10
    months, compared with 38 months for non-churned customers.
-   **Monthly charges:** Churned customers had a median monthly charge
    of 79.65 dataset currency units, compared with 64.43 for non-churned
    customers.

These are observed associations in the dataset, not proof of causation.

## Business Recommendations

1.  Test longer-term contract incentives for month-to-month customers.
2.  Improve onboarding and proactive engagement during the first months
    of the customer lifecycle.
3.  Investigate billing friction and payment experience among electronic
    check users.
4.  Review pricing, reliability, installation experience, and support
    for fiber optic customers.
5.  Test relevant Online Security and Tech Support bundles.
6.  Use churn-risk scores to prioritize retention outreach, while
    monitoring false positives and missed churners.

## How to Run

Clone or download the repository, then create a Python environment.

``` bash
python -m venv .venv
```

Activate the environment:

**Windows**

``` bash
.venv\Scripts\activate
```

**macOS / Linux**

``` bash
source .venv/bin/activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Launch Jupyter:

``` bash
jupyter notebook
```

Run the notebooks in numerical order, starting with
`00_Data_Understanding_EDA.ipynb`.

> Keep the raw CSV at `data/raw/Telco-Customer-Churn.csv` so the
> relative paths used in the notebooks resolve correctly.

## Limitations

-   The dataset is observational; segment differences do not establish
    causation.
-   The 11 missing `TotalCharges` values for customers with zero tenure
    were filled with zero based on a domain assumption.
-   Model performance may vary on new customers, other providers, or
    future time periods.
-   Threshold selection and model tuning can introduce selection
    optimism; a stricter nested validation design would provide a more
    conservative estimate.
-   No intervention outcomes, customer lifetime value, campaign costs,
    or profit margins were available to calculate retention ROI.
-   Model calibration, subgroup fairness, drift monitoring, and
    prospective campaign testing are needed before production use.

## Report

See
[`reports/Customer_Churn_Analysis_Report.pdf`](reports/Customer_Churn_Analysis_Report.pdf)
for the detailed project report.

## Disclaimer

This project is an analytical and educational case study. The churn
model is a decision-support tool and should not be used as the sole
basis for customer treatment or automated retention decisions.
