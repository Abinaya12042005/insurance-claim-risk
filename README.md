# 🛡️ Insurance Claim Prediction & Risk Analytics

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://insurance-claim-risk-q8dhdhvakny7fmjhdswgv6.streamlit.app/)

An end-to-end analytics project that profiles, cleans, tests and models a synthetic insurance claims dataset to flag **high-risk claims** for manual review, with an interactive Streamlit app.

🔗 **Live App:** https://insurance-claim-risk-q8dhdhvakny7fmjhdswgv6.streamlit.app/
📓 **Notebook:** [notebook.ipynb](notebook.ipynb) (runs top to bottom in Google Colab)

> **Note:** The dataset is synthetic (generated in Python) and the risk label was built from a formula, so the metrics below reflect patterns built into the data and will not match real-world performance. The focus of this project is the complete analytics workflow.

---

## 📌 Problem Statement
Insurers need to identify risky claims early and route them for manual review. This project builds a pipeline that profiles claim data, finds the drivers of risk, tests them statistically and predicts whether a claim is high risk.

## 📊 Dataset
- 25,000 synthetic claims plus 300 deliberately duplicated rows (25,300 raw rows)
- Columns: age, gender, city, policy type, sum insured, premium, previous claims, days to report, claim amount, claim status, high-risk flag (target)
- Data-quality issues injected on purpose: about 3% missing values in three columns, duplicate rows and 50 extreme outliers
- About 30% of claims are labelled high risk

## 🔄 Workflow
1. **Data generation:** synthetic dataset with injected nulls, duplicates and outliers (fixed random seed, so results are reproducible)
2. **SQL analysis (DuckDB):** policy-wise summaries, duplicate detection and missing-value checks
3. **Data cleaning:** removed 299 duplicates, treated 50 extreme outliers (IQR method) and imputed 2,269 missing values (median / mode)
4. **EDA:** distributions, risk by previous claims and reporting delay, correlation heatmap (Matplotlib, Seaborn)
5. **Feature engineering:** claim-to-sum-insured and claim-to-premium ratios, one-hot encoding
6. **Modelling:** Logistic Regression and Random Forest with 5-fold cross-validation; `claim_status` excluded to avoid data leakage
7. **Tuning:** Optuna (20 trials), class-weight balancing and a stability check across 5 random seeds
8. **Statistical testing:** SciPy (Welch t-test, chi-square) and Statsmodels logistic regression with odds ratios
9. **Deployment:** Streamlit app for interactive risk prediction

## 📈 Model Results (test set, 5,001 claims)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 87.1% | 0.806 | 0.749 | 0.776 | 0.931 |
| Random Forest (baseline) | 87.0% | 0.824 | 0.720 | 0.768 | 0.925 |
| Random Forest (Optuna-tuned) | 85.1% | 0.715 | 0.837 | 0.771 | 0.925 |

- Optuna tuning with class balancing raised high-risk **recall from 72% to 84%** (precision dropped from 82% to 72%, F1 stayed about the same)
- **Stability:** F1 across 5 random seeds ranged 0.770 to 0.772 (std 0.0006)
- Simple Logistic Regression performed as well as the Random Forest, which is expected because the synthetic risk score was built from a linear formula

### Decision threshold
Missing a risky claim costs more than an extra manual review, so recall matters more than precision here.

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 | 0.715 | 0.837 | 0.771 |
| 0.45 | 0.684 | 0.864 | 0.763 |
| **0.40 (used in app)** | 0.652 | 0.893 | 0.754 |
| 0.35 | 0.615 | 0.908 | 0.733 |
| 0.30 | 0.575 | 0.924 | 0.709 |

At 0.40 the model catches about 89% of high-risk claims while sending roughly 4 in 10 claims to manual review.

## 🔬 Statistical Tests

| Test | Result | Interpretation |
|---|---|---|
| Welch t-test (claim amount, high vs low risk) | mean ₹3.89 lakh vs ₹2.23 lakh, p < 0.001 | High-risk claims are significantly larger |
| Chi-square (policy type vs claim status) | p = 0.30 | No significant relationship; policy type does not drive rejection |

**Logistic regression (Statsmodels), odds ratios:**

| Feature | Odds ratio | p-value | Meaning |
|---|---|---|---|
| Previous claims | 5.61 | < 0.001 | Each extra previous claim multiplies the odds of high risk by about 5.6 |
| Claim amount (per ₹1 lakh) | 2.02 | < 0.001 | Each extra ₹1 lakh doubles the odds |
| Days to report | 1.11 | < 0.001 | Each extra day of delay raises the odds by about 11% |
| Age | 0.999 | 0.42 | Not significant |
| Premium | 1.000 | 0.32 | Not significant |

The Random Forest feature importance agrees: previous claims, days to report and claim amount are the top three drivers.

## 🖼️ Charts

| | |
|---|---|
| ![EDA](screenshots/eda_charts.png) | ![Correlation](screenshots/correlation_heatmap.png) |
| ![Confusion matrix](screenshots/confusion_matrix.png) | ![Feature importance](screenshots/feature_importance.png) |

## 🖥️ Streamlit App
Enter claim details (age, gender, city, policy type, sum insured, premium, claim amount, previous claims, days to report) and get:
- High-risk probability
- Risk decision (high / low) using the 0.40 threshold
- Rule-based key factors behind the decision

![App Screenshot](screenshots/app.png)

## 🛠️ Tech Stack
Python, Pandas, NumPy, DuckDB (SQL), SciPy, Statsmodels, Scikit-learn, Optuna, Matplotlib, Seaborn, Streamlit, Google Colab

## 📁 Project Structure
```
├── app.py                  # Streamlit app
├── risk_model.pkl          # Trained (Optuna-tuned) Random Forest
├── model_meta.json         # Feature order and decision threshold
├── requirements.txt        # Dependencies
├── notebook.ipynb          # Full analysis notebook
└── screenshots/            # App and chart images
```

## ▶️ Run Locally
```bash
git clone https://github.com/Abinaya12042005/insurance-claim-risk.git
cd insurance-claim-risk
pip install -r requirements.txt
streamlit run app.py
```
To reproduce the analysis, open `notebook.ipynb` in Google Colab and run the cells in order.

## ⚠️ Limitations
- Synthetic data:
