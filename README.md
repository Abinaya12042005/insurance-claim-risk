# 🛡️ Insurance Claim Prediction & Risk Analytics

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://insurance-claim-risk-q8dhdhvakny7fmjhdswgv6.streamlit.app/)

An end-to-end analytics project that cleans, analyses and models a synthetic insurance claims dataset to flag **high-risk claims** for manual review, with an interactive Streamlit app.

🔗 **Live App:** https://insurance-claim-risk-q8dhdhvakny7fmjhdswgv6.streamlit.app/

> **Note:** The dataset is synthetic (generated in Python), so the model metrics reflect the patterns built into the data and will not match real-world performance. The focus of this project is the complete analytics workflow.

---

## 📌 Problem Statement
Insurers need to identify risky claims early so they can route them for manual review. This project builds a pipeline that profiles claim data, finds risk drivers and predicts whether a claim is high risk.

## 📊 Dataset
- 25,000 synthetic claims (+300 deliberately duplicated rows), generated with Python
- Columns: age, gender, city, policy type, sum insured, premium, previous claims, days to report, claim amount, claim status, high-risk flag (target)
- Deliberate data-quality issues added: missing values, duplicates and extreme outliers

## 🔄 Workflow
1. **Data generation:** synthetic dataset with injected nulls, duplicates and outliers
2. **SQL analysis (DuckDB):** group-by summaries, window functions (RANK), duplicate and missing-value checks
3. **Data cleaning:** removed 299 duplicates, treated 50 extreme outliers (IQR method), imputed 2,269 missing values (median / mode)
4. **EDA:** distributions, risk by policy type, previous claims and reporting delay, correlation heatmap (Matplotlib, Seaborn)
5. **Feature engineering:** claim-to-sum-insured and claim-to-premium ratios; one-hot encoding
6. **Modelling:** Logistic Regression and Random Forest with 5-fold cross-validation; `claim_status` excluded to avoid data leakage
7. **Tuning:** Optuna (20 trials), class-weight balancing and stability check across 5 random seeds
8. **Deployment:** Streamlit app for interactive risk prediction

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 87.1% | 0.81 | 0.75 | 0.78 | 0.93 |
| Random Forest (baseline) | 87.0% | 0.82 | 0.72 | 0.77 | 0.92 |
| Random Forest (Optuna-tuned) | 85.1% | 0.72 | 0.84 | 0.77 | 0.93 |

- Optuna tuning with class balancing raised high-risk **recall from 72% to 84%**
- Stability across 5 random seeds: F1 std = **0.0006**
- A **0.40 decision threshold** raises recall to about 89% (trade-off: lower precision), since missing a risky claim costs more than an extra manual review
- **Top risk drivers:** previous claims, days to report, claim amount

## 🖥️ Streamlit App
Enter claim details (age, city, policy type, sum insured, premium, claim amount, previous claims, days to report) and get:
- High-risk probability
- Risk decision (high / low) based on the tuned threshold
- Rule-based, business-friendly key factors

![App Screenshot](screenshots/app.png)

## 🛠️ Tech Stack
Python, Pandas, NumPy, DuckDB (SQL), Matplotlib, Seaborn, Scikit-learn, Optuna, Streamlit, Google Colab

## 📁 Project Structure
```
├── app.py                  # Streamlit app
├── risk_model.pkl          # Trained Random Forest model
├── model_meta.json         # Feature order and decision threshold
├── requirements.txt        # Dependencies
├── notebook.ipynb          # Full analysis notebook
└── screenshots/            # App and chart screenshots
```

## ▶️ Run Locally
```bash
git clone https://github.com/Abinaya12042005/insurance-claim-risk.git
cd insurance-claim-risk
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations
- Synthetic data: results are for demonstration only
- Risk labels were generated from a formula, so simple models perform well; real claims data would need more careful validation

## 👩‍💻 Author
**Abinayaa J** | [LinkedIn](https://www.linkedin.com/in/abinaya-j-69549227b) | [GitHub](https://github.com/Abinaya12042005)
