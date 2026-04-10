import streamlit as st
import pandas as pd
import pickle
import os

os.environ["LOKY_MAX_CPU_COUNT"] = "1"

st.set_page_config(page_title="HealthRisk AI")

st.title("🏥 HealthRisk AI")
st.caption("Healthcare + Financial Risk System")

model = pickle.load(open("model_hr.pkl", "rb"))

# ---------------- INPUT ----------------
age = st.slider("Age", 20, 80, 40)
chol = st.slider("Cholesterol", 100, 400, 200)
bp = st.slider("Resting BP", 80, 200, 120)
max_hr = st.slider("Max Heart Rate", 60, 200, 150)

# Simplified input mapping
input_df = pd.DataFrame([{
    'age': age,
    'trestbps': bp,
    'chol': chol,
    'thalach': max_hr
}])

# Fill missing columns
for col in model.feature_names_in_:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[model.feature_names_in_]

# ---------------- PREDICTION ----------------
prob = model.predict_proba(input_df)[0][1]

# ---------------- LOSS ----------------
cost = 50000  # avg insurance cost
loss = prob * cost

# ---------------- RISK LEVEL ----------------
if prob < 0.3:
    level = "Low 🟢"
elif prob < 0.7:
    level = "Medium 🟡"
else:
    level = "High 🔴"

# ---------------- OUTPUT ----------------
st.subheader("📊 Results")

st.metric("Health Risk", f"{prob*100:.2f}%")
st.metric("Risk Level", level)
st.metric("Estimated Insurance Loss (₹)", f"{loss:,.0f}")

st.progress(int(prob * 100))

st.markdown("---")
st.caption("Developed by Subhash Patel 🚀")