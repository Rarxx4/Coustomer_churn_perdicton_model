"""Thin Streamlit client for the FastAPI backend — no ML/business logic lives here.
Every prediction, explanation, and recommendation comes from an HTTP call to the API,
so the frontend and backend can be deployed, scaled, and demoed independently.
"""
import os

import pandas as pd
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Customer Churn Retention System", page_icon="📉", layout="wide")

RISK_COLOR = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}


def render_customer_form():
    with st.form("customer_form"):
        st.subheader("Customer Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)

        with col2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

        with col3:
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        st.divider()
        col4, col5, col6 = st.columns(3)
        with col4:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        with col5:
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
            ])
        with col6:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=840.0)

        submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

    if not submitted:
        return None

    return {
        "gender": gender, "SeniorCitizen": senior_citizen, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone_service,
        "MultipleLines": multiple_lines, "InternetService": internet_service,
        "OnlineSecurity": online_security, "OnlineBackup": online_backup,
        "DeviceProtection": device_protection, "TechSupport": tech_support,
        "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
        "Contract": contract, "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method, "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }


def render_prediction_result(result: dict):
    risk = result["risk_level"]
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Churn Probability", f"{result['churn_probability']:.1%}")
        st.markdown(f"### {RISK_COLOR.get(risk, '')} {risk} Risk — {result['prediction']}")
    with col2:
        st.markdown("**Top contributing factors**")
        for factor in result["explanation"]["top_factors"]:
            arrow = "⬆️" if factor["direction"] == "increases_risk" else "⬇️"
            st.write(f"{arrow} {factor['human_readable']}")


def render_recommendation(rec: dict):
    st.markdown(f"### Risk Level: {RISK_COLOR.get(rec['risk_level'], '')} {rec['risk_level']}")
    st.caption(rec["churn_analysis"]["reasoning"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Recommended Actions**")
        for action in rec["recommendation"]["recommended_actions"]:
            st.write(f"- {action}")
        st.info(f"**Estimated impact:** {rec['business_impact']}")

    with col2:
        st.markdown("**Business Rationale**")
        st.write(rec["recommendation"]["business_rationale"])
        st.caption(f"Synthesized by: {rec['recommendation']['synthesized_by']}")

    with st.expander("Retrieved knowledge-base context"):
        for doc in rec["retrieved_context"]:
            st.markdown(f"**{doc['source']}** (relevance: {doc['relevance_score']:.2f})")
            st.write(doc["content"])
            st.divider()


def single_prediction_tab():
    payload = render_customer_form()
    if payload is None:
        return

    try:
        response = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Could not reach the backend at {BACKEND_URL}: {exc}")
        return

    result = response.json()
    st.session_state["last_prediction"] = {"payload": payload, "result": result}

    st.divider()
    render_prediction_result(result)

    st.divider()
    if st.button("Generate Retention Recommendation (Multi-Agent)", use_container_width=True):
        with st.spinner("Running Churn Analysis → Retrieval → Recommendation agents..."):
            try:
                rec_response = requests.post(f"{BACKEND_URL}/recommend", json=payload, timeout=60)
                rec_response.raise_for_status()
            except requests.RequestException as exc:
                st.error(f"Recommendation request failed: {exc}")
                return
        render_recommendation(rec_response.json())


def batch_prediction_tab():
    st.subheader("Batch Prediction")
    st.write("Upload a CSV with the standard Telco columns (customerID optional).")
    uploaded = st.file_uploader("Customer CSV", type=["csv"])

    if uploaded is None:
        return

    if st.button("Run Batch Prediction"):
        with st.spinner("Scoring customers..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
                response = requests.post(f"{BACKEND_URL}/predict-batch", files=files, timeout=120)
                response.raise_for_status()
            except requests.RequestException as exc:
                st.error(f"Could not reach the backend at {BACKEND_URL}: {exc}")
                return

        data = response.json()
        summary = data["summary"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Customers", summary["total_customers"])
        col2.metric("High Risk", summary["high_risk_count"])
        col3.metric("Medium Risk", summary["medium_risk_count"])
        col4.metric("Low Risk", summary["low_risk_count"])

        st.dataframe(pd.DataFrame(data["predictions"]), use_container_width=True)


def main():
    st.title("📉 Customer Churn Retention System")
    st.caption(f"Backend: {BACKEND_URL}")

    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=5).json()
        status_line = (
            f"Model loaded: {'✅' if health.get('model_loaded') else '❌'} · "
            f"Vector store loaded: {'✅' if health.get('vector_store_loaded') else '❌'}"
        )
        st.caption(status_line)
    except requests.RequestException:
        st.warning(f"Backend not reachable at {BACKEND_URL}. Start it with `uvicorn app.main:app`.")

    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])
    with tab1:
        single_prediction_tab()
    with tab2:
        batch_prediction_tab()


if __name__ == "__main__":
    main()
