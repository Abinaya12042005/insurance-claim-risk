import streamlit as st  # web app library
import pandas as pd  # table work
import joblib  # model load
import json  # meta load

st.set_page_config(page_title="Insurance Claim Risk Predictor", page_icon="🛡️")  # page title and icon

model = joblib.load("risk_model.pkl")  # trained model load
meta = json.load(open("model_meta.json"))  # columns and threshold load
cols, threshold = meta["columns"], meta["threshold"]  # separate-a edukrom

st.title("🛡️ Insurance Claim Risk Predictor")  # main title
st.caption("Trained on a synthetic 25,000-record claims dataset. For demonstration only.")  # synthetic nu clear-a sollrom

c1, c2 = st.columns(2)  # 2 columns layout
with c1:  # left column
    age = st.slider("Age", 18, 75, 35)  # age slider
    gender = st.selectbox("Gender", ["Male", "Female"])  # gender dropdown
    city = st.selectbox("City", ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Trichy"])  # city dropdown
    policy = st.selectbox("Policy Type", ["Health", "Home", "Life", "Motor"])  # policy dropdown
with c2:  # right column
    sum_insured = st.number_input("Sum Insured (₹)", 100000, 2000000, 800000, step=50000)  # insured amount
    premium = st.number_input("Annual Premium (₹)", 2000, 60000, 20000, step=1000)  # premium
    claim_amount = st.number_input("Claim Amount (₹)", 1000, 1000000, 200000, step=10000)  # claim amount
    prev_claims = st.slider("Previous Claims", 0, 8, 1)  # past claims
    days = st.slider("Days to Report", 0, 60, 10)  # reporting delay

if st.button("Predict Risk"):  # button click panna
    row = pd.DataFrame([{  # oru row DataFrame
        "age": age, "sum_insured": sum_insured, "premium": premium,  # numeric inputs
        "previous_claims": prev_claims, "days_to_report": days, "claim_amount": claim_amount,  # numeric inputs
        "claim_to_sum_ratio": claim_amount / sum_insured,  # engineered feature 1
        "claim_to_premium_ratio": claim_amount / premium,  # engineered feature 2
        "gender_Male": int(gender == "Male"),  # one-hot gender
        f"city_{city}": 1,  # one-hot city
        f"policy_type_{policy}": 1,  # one-hot policy
    }])
    row = row.reindex(columns=cols, fill_value=0)  # training column order, missing ones 0

    prob = model.predict_proba(row)[0, 1]  # high risk probability
    st.metric("High-Risk Probability", f"{prob:.1%}")  # probability kaattu
    st.progress(float(prob))  # progress bar

    if prob >= threshold:  # threshold-ku mela na
        st.error("⚠️ HIGH RISK: recommend manual review.")  # high risk message
    else:  # kammi na
        st.success("✅ LOW RISK: suitable for standard processing.")  # low risk message

    reasons = []  # reasons list
    if prev_claims >= 3: reasons.append("multiple previous claims")  # rule 1
    if days > 30: reasons.append("late reporting")  # rule 2
    if claim_amount / sum_insured > 0.3: reasons.append("claim is a large share of sum insured")  # rule 3
    if reasons:  # reasons irundha
        st.write("**Key factors:** " + ", ".join(reasons) + ".")  # kaattu
