# AI Customer Churn Prediction & Retention Strategy

## 1. Problem Statement

Build an AI agent that predicts whether a telecom customer is likely to
churn (stop being a customer) and recommends a retention strategy for
customers at risk.

## 2. Project Objective

Given a customer's account and service details, produce:
- a churn prediction (Yes/No)
- a churn probability (0–100%)
- a risk category (LOW / MEDIUM / HIGH)
- the key factors associated with that risk
- a personalized, business-appropriate retention recommendation

## 3. Key Features

- Deep Neural Network (DNN) trained on the Telco Customer Churn dataset
- Reusable, saved preprocessing pipeline (no retraining needed to predict)
- Single-customer prediction via a Streamlit form
- Batch prediction via CSV upload, with a downloadable results file
- Rule-based retention recommendation engine with explained reasons
- Model performance dashboard (accuracy, precision, recall, F1, ROC-AUC, plots)
- Business insights view (risk distribution, priority customer list)

## 4. Dataset

**Telco Customer Churn** (Kaggle: `blastchar/telco-customer-churn`),
`WA_Fn-UseC_-Telco-Customer-Churn.csv`, ~7,043 customers, ~26% churn rate.
Place the file in `data/` before training.

## 5. ML Approach

The official project spec lists three candidate architectures: **DNN**,
**TabNet**, and **Wide & Deep Network**. Given the 2-day timeline, a
**DNN was chosen as the primary, fully-implemented model**. TabNet and
Wide & Deep are documented as future enhancements (Section 14) — the
code is structured (`src/model.py` is separate from `src/train.py`) so an
additional model could be added and compared later without rewriting the
pipeline.

## 6. DNN Architecture

```
Input (46 features after preprocessing)
  -> Dense(64) -> ReLU -> Dropout(0.3)
  -> Dense(32) -> ReLU -> Dropout(0.2)
  -> Dense(16) -> ReLU
  -> Dense(1)  -> Sigmoid
```

- Loss: Binary Cross-Entropy
- Optimizer: Adam
- Regularization: two Dropout layers to reduce overfitting on this
  relatively small (~7k row) dataset
- Early stopping on validation loss (patience 8, restores best weights)
- Class weighting to correct for the ~26% churn class imbalance

## 7. Preprocessing Approach

1. Load the raw CSV.
2. **TotalCharges** arrives as text and contains 11 blank values (all
   customers with `tenure = 0`, i.e. brand-new accounts that haven't been
   billed yet). These are converted to numeric and filled with `0` — a
   known correct value, not an imputed guess.
3. Drop exact duplicate rows, if any.
4. Recast `SeniorCitizen` from `0/1` to `No/Yes` so it's encoded
   consistently with the other Yes/No fields.
5. Stratified 70/15/15 train/validation/test split (preserves the churn
   ratio in every split).
6. `StandardScaler` on the numeric columns (`tenure`, `MonthlyCharges`,
   `TotalCharges`); `OneHotEncoder` on all categorical columns — combined
   in a single `ColumnTransformer`, fit **only** on the training split to
   avoid data leakage, then saved to `models/preprocessor.joblib`.

## 8. Model Evaluation

Accuracy alone is misleading here: since ~73% of customers don't churn, a
model that always predicts "No churn" scores ~73% accuracy while catching
zero at-risk customers. **Recall on the churn class** matters most for
this business problem, because a missed churner (false negative) is far
costlier than one unnecessary retention offer (false positive).

**Test set results:**

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 77.01% |
| Precision | 55.11% |
| Recall    | 72.95% |
| F1 Score  | 62.79% |
| ROC-AUC   | 84.06% |

Plots (`outputs/`): `loss_curve.png`, `accuracy_curve.png`, `roc_curve.png`,
`confusion_matrix.png`.

## 9. Risk Classification

Churn probability is converted into a business-friendly risk level using
configurable thresholds (`src/predict.py`):

| Probability | Risk Level |
|-------------|------------|
| 0% – 30%    | LOW        |
| 30% – 60%   | MEDIUM     |
| 60% – 100%  | HIGH       |

These are business rules, not model outputs — they can be changed freely
to match a company's actual risk tolerance.

## 10. Retention Strategy

`src/retention.py` is a **rule-based** engine (not a second ML model) that
turns a customer's attributes plus their risk level into concrete actions
with reasons:

- **HIGH risk** → intervention-focused (e.g. immediate retention call,
  contract incentive, discount/plan review, tech-support offer)
- **MEDIUM risk** → proactive engagement (e.g. check-in survey, the same
  attribute-based offers at a lighter touch)
- **LOW risk** → relationship/loyalty (e.g. loyalty rewards, referral
  program, upsell opportunities)

**These are business suggestions, not guaranteed outcomes**, and none of
them are medical, legal, or financial advice.

## 11. System Architecture

```
Customer Info (form or CSV)
        ↓
Preprocessing (src/preprocessing.py) — saved encoders/scaler
        ↓
DNN Model (src/model.py, trained by src/train.py) — saved .keras file
        ↓
Prediction (src/predict.py) — probability + risk level
        ↓
Retention Engine (src/retention.py) — recommendations + reasons
        ↓
Unified Pipeline (src/pipeline.py)
        ↓
Streamlit Dashboard (app.py)
```

## 12. Folder Structure

```
customer_churn_ai/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── churn_dnn.keras
│   └── preprocessor.joblib
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   ├── retention.py
│   └── pipeline.py
└── outputs/
    ├── loss_curve.png
    ├── accuracy_curve.png
    ├── roc_curve.png
    └── confusion_matrix.png
```

## 13. Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

## 14. How to Run Each Stage

```bash
# 1. Preprocessing checkpoint (optional sanity check)
python src/preprocessing.py

# 2. Train the model (only needed once, or to retrain)
python src/train.py

# 3. Test single-customer prediction
python src/predict.py

# 4. Test the retention engine
python src/retention.py

# 5. Test the unified prediction + retention pipeline
python src/pipeline.py

# 6. Launch the dashboard
streamlit run app.py
```

## 15. Example Usage

Input: Male, no senior citizen, has a partner, no dependents, 8 months
tenure, Fiber optic internet, month-to-month contract, ₹75 monthly
charges, ₹600 total charges.

Output:
```
CHURN PREDICTION
Prediction: HIGH CHURN RISK
Churn Probability: ~80%
Risk Level: HIGH

Recommended Actions:
1. Schedule an immediate retention call
2. Offer an incentive to switch to a 1-year or 2-year contract
3. Offer a personalized discount or plan review
4. Offer a free trial of the technical support package
```

## 16. Limitations

- Trained on a single historical dataset (~7k rows from one telecom
  company); may not generalize to other markets or providers.
- Precision (55%) means roughly half of predicted "churn" cases are false
  alarms — acceptable for prioritizing outreach, not for punitive actions.
- Retention recommendations are rule-based on a handful of attributes, not
  personalized by a second learned model.
- Risk thresholds (30%/60%) are business defaults, not statistically
  derived cutoffs — they should be revisited with real campaign data.
- This is a decision-support tool: predictions are probabilities based on
  historical patterns, not guarantees about any individual customer.

## 17. Future Enhancements

- Add TabNet and/or a Wide & Deep model and compare against the DNN
- Add SHAP-based explainability for per-customer feature attribution
- Real-time CRM integration for automatic outreach triggers
- Automated, segmented retention campaigns
- Advanced customer segmentation (clustering)
- Personalized (rather than rule-based) offer generation
- Cloud deployment and continuous model monitoring/retraining