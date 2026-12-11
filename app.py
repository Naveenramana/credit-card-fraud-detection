
import pandas as pd
import joblib
import streamlit as st

from src.database import create_database, save_prediction, get_recent_predictions


# Page setup

df = pd.read_csv("dataset/creditcard.csv")
df = df.drop_duplicates().reset_index(drop=True)

model = joblib.load("models/random_forest.joblib")
st.set_page_config(page_title="Fraud Detection", page_icon="🔐", layout="wide")

# Load data and model

create_database()

# Dashboard title
st.title("🔐 Credit Card Fraud Detection")
st.write("Detect potentially fraudulent credit card transactions.")

# Summary
records = get_recent_predictions(100000)
total = len(records)
fraud = sum(row["prediction"] == 1 for row in records)

col1, col2, col3 = st.columns(3)
col1.metric("Total Analyzed", total)
col2.metric("Fraud Alerts", fraud)
col3.metric("Legitimate", total - fraud)

st.divider()

# Transaction analysis
st.subheader("Analyze Transaction")

transaction_id = st.number_input(
    "Enter transaction row number",
    min_value=0,
    max_value=len(df) - 1,
    step=1
)

if st.button("Analyze Transaction"):

    transaction = df.iloc[[int(transaction_id)]]
    X = transaction.drop("Class", axis=1)

    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    amount = float(transaction["Amount"].iloc[0])
    actual = int(transaction["Class"].iloc[0])

    save_prediction(
        int(transaction_id), amount, prediction,
        probability, actual
    )

    st.session_state["result"] = (prediction, probability, actual, amount)

# Display result
if "result" in st.session_state:

    prediction, probability, actual, amount = st.session_state["result"]

    if prediction == 1:
        st.error("⚠️ Potential Fraud Detected")
    else:
        st.success("✅ Legitimate Transaction")

    st.metric("Fraud Probability", f"{probability:.2%}")
    st.write("Transaction Amount:", amount)
    st.write("Actual Dataset Label:", "Fraud" if actual == 1 else "Legitimate")

st.divider()

# Prediction history
st.subheader("Recent Prediction History")

history = pd.DataFrame(get_recent_predictions(20))

if not history.empty:
    history["prediction"] = history["prediction"].map({
        0: "Legitimate",
        1: "Potential Fraud"
    })
    history["fraud_probability"] = history["fraud_probability"].map(
        lambda x: f"{x:.2%}"
    )
    st.dataframe(history, use_container_width=True, hide_index=True)
else:
    st.info("No predictions available yet.")
