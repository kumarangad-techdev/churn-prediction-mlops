import streamlit as st

st.set_page_title("ChurnOps")
st.title("ChurnOps")
st.write("Prediction UI. Configure API_URL and call POST /predict in deployment.")
api_url = st.text_input("API URL", "http://localhost:8000")
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly = st.number_input("Monthly charges", 0.0, 300.0, 70.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
st.metric("Example tenure", tenure)
st.metric("Example monthly charges", monthly)
st.caption(f"Contract: {contract}; API: {api_url}")
st.page_link("https://evidentlyai.com", label="Drift report platform", icon="📊")
