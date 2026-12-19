
import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Detection System")
st.write("An ML-based application to identify spam and legitimate emails.")

MODEL_PATH = "models/spam_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found! First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Enter Email Details")

subject = st.text_input("Email Subject")

email_text = st.text_area(
    "Email Content",
    height=200,
    placeholder="Paste your email content here..."
)

if st.button("Check Email", type="primary"):

    if not subject.strip() and not email_text.strip():
        st.warning("Please enter an email subject or content.")

    else:
        combined_text = subject + " " + email_text

        prediction = model.predict([combined_text])[0]

        st.divider()

        if prediction == 1:
            st.error("🚨 SPAM EMAIL DETECTED!")
            st.write("This email is classified as spam.")
        else:
            st.success("✅ NOT SPAM")
            st.write("This email is classified as legitimate.")

st.divider()
st.caption("Powered by Machine Learning | Spam Detection Project")
