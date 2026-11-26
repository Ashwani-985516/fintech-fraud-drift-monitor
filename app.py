from datetime import datetime
import hashlib
import io
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from drift_monitor import (
    DRIFT_FEATURES,
    FRAUD_PROBABILITY_FEATURE,
    build_drift_summary,
    simulate_drifted_production_data,
)
from predictor import FraudPredictor


PROJECT_ROOT = Path(__file__).resolve().parent
LOCKED_THRESHOLD = 0.60
DEMO_OTP_NOTICE = "Demo only — no real payment or OTP provider is connected."

st.set_page_config(
    page_title="FinTech Fraud Detector",
    page_icon="💳",
    layout="wide",
)
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f8fafc 0%, #e8f0ff 100%); }
    [data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #f9fafc;
        padding: 16px;
        border-radius: 14px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 12px; }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 10px 10px 0 0;
        padding: 0 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor():
    return FraudPredictor(
        model_path=str(PROJECT_ROOT / "xgboost_fraud_model.pkl"),
        preprocessor_path=str(PROJECT_ROOT / "preprocessor.pkl"),
        threshold=LOCKED_THRESHOLD,
    )


predictor = load_predictor()
st.title("FinTech Real-Time Fraud Detection")
st.caption("Secure checkout simulation · XGBoost · Decision threshold 60%")

if "recent_live_transactions" not in st.session_state:
    st.session_state.recent_live_transactions = []
if "latest_payment" not in st.session_state:
    st.session_state.latest_payment = None
if "batch_scan" not in st.session_state:
    st.session_state.batch_scan = None
if "simulated_drift_data" not in st.session_state:
    st.session_state.simulated_drift_data = None


@st.cache_data
def load_drift_reference() -> pd.DataFrame:
    reference = pd.read_csv(PROJECT_ROOT / "reference_data.csv")
    feature_columns = predictor.preprocessor.feature_columns_
    missing_columns = sorted(set(feature_columns) - set(reference.columns))
    if missing_columns:
        raise ValueError(
            "Reference data is missing model features: "
            + ", ".join(missing_columns)
        )
    if reference.empty:
        raise ValueError("Reference data contains no rows.")
    return reference.loc[:, feature_columns]


def build_payment_payload(
    amount: float,
    card_network: str,
    card_type: str,
    unusual_device_location: bool,
) -> dict:
    suspicious_features = {
        "ProductCD": "C",
        "card1": 4663,
        "addr1": 330.0,
        "dist1": 3000.0,
        "P_emaildomain": "gmail.com",
        "C1": 50.0,
        "C2": 50.0,
        "D1": 0.0,
        "DeviceType": "desktop",
        "DeviceInfo": "Android Phone",
        "id_30": "Windows 10",
        "id_31": "safari 17.0",
    }
    normal_features = {
        "ProductCD": "W",
        "card1": 4663,
        "addr1": 330.0,
        "dist1": 0.0,
        "P_emaildomain": "gmail.com",
        "C1": 1.0,
        "C2": 1.0,
        "D1": 30.0,
        "DeviceType": "mobile",
        "DeviceInfo": "iPhone",
        "id_30": "iOS 17",
        "id_31": "safari 17.0",
    }
    features = suspicious_features if unusual_device_location else normal_features
    return {
        "TransactionID": time.time_ns() // 1_000,
        "TransactionDT": int(time.time()),
        "TransactionAmt": amount,
        **features,
        "card4": card_network,
        "card6": card_type,
    }


def decision_status(risk_level: str) -> str:
    if risk_level == "HIGH RISK":
        return "Blocked"
    if risk_level == "MEDIUM RISK":
        return "OTP Required"
    return "Approved & Sent"


def normalize_risk_level(risk_level: str) -> str:
    return {
        "HIGH RISK (FRAUD)": "HIGH RISK",
        "MEDIUM RISK (REVIEW)": "MEDIUM RISK",
        "LOW RISK (SAFE)": "LOW RISK",
    }.get(risk_level, risk_level)


def update_recent_status(transaction_id: int, status: str) -> None:
    for transaction in st.session_state.recent_live_transactions:
        if transaction["Transaction ID"] == transaction_id:
            transaction["Status"] = status
            break


checkout_tab, batch_tab, drift_tab = st.tabs(
    [
        "Live Payment Checkout (Send Money)",
        "Batch CSV Fraud Scan",
        "Data Drift Monitor (PSI)",
    ]
)

with checkout_tab:
    st.subheader("Send money")
    st.write("Enter the recipient and payment details. Risk signals are generated in the background.")

    with st.form("checkout_form"):
        receiver = st.text_input("Receiver Name", placeholder="Vikas or Amazon")
        amount = st.number_input(
            "Transaction Amount ($)",
            min_value=1.0,
            value=150.0,
            step=10.0,
        )
        input_col1, input_col2 = st.columns(2)
        with input_col1:
            card_network = st.selectbox(
                "Card Network",
                ["visa", "mastercard", "american express", "discover"],
            )
        with input_col2:
            card_type = st.selectbox("Card Type", ["debit", "credit"])
        unusual_mode = st.checkbox(
            "Simulate High-Risk / Unusual Device & Location",
            value=False,
            help="Adds unusual distance, transaction velocity, and mismatched device signals.",
        )
        pay_now = st.form_submit_button("Pay Now", type="primary", use_container_width=True)

    if pay_now:
        if not receiver.strip():
            st.error("Enter a receiver name before paying.")
        else:
            payload = build_payment_payload(
                amount,
                card_network,
                card_type,
                unusual_mode,
            )
            result = predictor.predict_single(payload)
            status = decision_status(result["risk_level"])
            transaction_id = payload["TransactionID"]
            payment = {
                "transaction_id": transaction_id,
                "receiver": receiver.strip(),
                "amount": float(amount),
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "result": result,
                "status": status,
            }
            st.session_state.latest_payment = payment
            st.session_state.recent_live_transactions.insert(
                0,
                {
                    "Time": payment["time"],
                    "Receiver": payment["receiver"],
                    "Amount ($)": payment["amount"],
                    "Fraud Prob %": result["fraud_probability"],
                    "Status": status,
                    "Transaction ID": transaction_id,
                },
            )
            st.session_state.recent_live_transactions = (
                st.session_state.recent_live_transactions[:50]
            )

    latest_payment = st.session_state.latest_payment
    if latest_payment is not None:
        result = latest_payment["result"]
        result["risk_level"] = normalize_risk_level(result["risk_level"])
        st.divider()
        metric_cols = st.columns(3)
        metric_cols[0].metric(
            "Fraud Probability", f"{result['fraud_probability']:.2f}%"
        )
        metric_cols[1].metric(
            "Decision Threshold", f"{result['threshold_used']:.0%}"
        )
        metric_cols[2].metric("Decision", result["risk_level"])

        if result["risk_level"] == "HIGH RISK":
            st.error("Transaction Blocked! Fraud Detected.")
        elif result["risk_level"] == "MEDIUM RISK":
            st.warning("Suspicious Pattern: OTP Verification Required")
            st.caption(DEMO_OTP_NOTICE)
            with st.form(f"otp_form_{latest_payment['transaction_id']}"):
                otp = st.text_input(
                    "Enter 6-digit OTP",
                    max_chars=6,
                    placeholder="6 digits",
                )
                verify_otp = st.form_submit_button("Confirm OTP")
            if verify_otp:
                if otp.isdigit() and len(otp) == 6:
                    latest_payment["status"] = "OTP Confirmed (Demo)"
                    st.session_state.latest_payment = latest_payment
                    update_recent_status(
                        latest_payment["transaction_id"],
                        latest_payment["status"],
                    )
                    st.success("Payment Approved & Sent! (Demo OTP confirmed.)")
                else:
                    st.error("Enter a valid 6-digit OTP.")
        else:
            st.success("Payment Approved & Sent!")

    st.divider()
    st.subheader("Recent Live Transactions")
    if st.session_state.recent_live_transactions:
        recent = pd.DataFrame(st.session_state.recent_live_transactions)
        st.dataframe(
            recent.drop(columns="Transaction ID"),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Your recent payment attempts will appear here.")

with batch_tab:
    st.subheader("Scan transaction CSV")
    st.write("Upload a CSV with raw transaction features to score transactions in one batch.")
    uploaded_file = st.file_uploader(
        "Choose a transaction CSV",
        type=["csv"],
        key="batch_csv_uploader",
    )

    upload_token: str | None = None
    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        upload_token = hashlib.sha256(uploaded_bytes).hexdigest()
        try:
            batch_input = pd.read_csv(io.BytesIO(uploaded_bytes))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as error:
            st.error(f"Could not read this CSV: {error}")
            batch_input = None

        if batch_input is not None:
            if batch_input.empty:
                st.error("The uploaded CSV contains no transaction rows.")
            elif st.button("Scan CSV", type="primary", key="scan_csv_button"):
                try:
                    scanned = predictor.predict_batch(batch_input)
                except (TypeError, ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state.batch_scan = {
                        "upload_token": upload_token,
                        "results": scanned,
                    }

    batch_scan = st.session_state.batch_scan
    if batch_scan is not None and upload_token is not None:
        if batch_scan["upload_token"] == upload_token:
            scanned = batch_scan["results"]
            total_scanned = len(scanned)
            flagged = scanned.loc[scanned["is_fraud"] == 1].sort_values(
                "fraud_probability",
                ascending=False,
            )
            flagged_count = len(flagged)
            fraud_rate = flagged_count / total_scanned if total_scanned else 0.0

            summary_cols = st.columns(3)
            summary_cols[0].metric("Total Scanned", f"{total_scanned:,}")
            summary_cols[1].metric("Frauds Flagged", f"{flagged_count:,}")
            summary_cols[2].metric("Fraud Rate", f"{fraud_rate:.2%}")

            st.subheader("Top 20 Highest-Risk Flagged Transactions")
            if flagged.empty:
                st.info("No transactions crossed the locked 60% fraud threshold.")
            else:
                display_columns = [
                    column
                    for column in (
                        "TransactionID",
                        "TransactionAmt",
                        "fraud_probability",
                        "risk_level",
                    )
                    if column in flagged.columns
                ]
                st.dataframe(
                    flagged[display_columns].head(20),
                    width="stretch",
                    hide_index=True,
                )

with drift_tab:
    st.subheader("MLOps Data Drift Monitor")
    st.write(
        "Compare production data with the saved training reference using "
        "Population Stability Index (PSI)."
    )

    try:
        reference_features = load_drift_reference()
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        st.error(f"Could not load reference data: {error}")
    else:
        source_mode = st.radio(
            "Current data source",
            ["Upload production CSV", "Simulate drifted production data"],
            horizontal=True,
        )

        current_features = None
        current_scores = None
        if source_mode == "Upload production CSV":
            drift_upload = st.file_uploader(
                "Upload a raw transaction CSV",
                type=["csv"],
                key="drift_csv_uploader",
            )
            if drift_upload is not None:
                try:
                    current_input = pd.read_csv(io.BytesIO(drift_upload.getvalue()))
                    if current_input.empty:
                        raise ValueError("The uploaded CSV contains no transaction rows.")
                    predictions = predictor.predict_batch(current_input)
                    current_features = predictor.preprocessor.transform(current_input)
                    current_scores = (
                        predictions["fraud_probability"].to_numpy(dtype="float64")
                        / 100.0
                    )
                except (
                    pd.errors.EmptyDataError,
                    pd.errors.ParserError,
                    UnicodeDecodeError,
                    TypeError,
                    ValueError,
                ) as error:
                    st.error(f"Could not analyze this CSV: {error}")
        else:
            if st.button(
                "Simulate Drifted Production Data",
                type="primary",
                key="simulate_drift_button",
            ):
                st.session_state.simulated_drift_data = (
                    simulate_drifted_production_data(reference_features)
                )

            current_features = st.session_state.simulated_drift_data
            if current_features is not None:
                current_scores = predictor.model.predict_proba(
                    current_features.loc[
                        :, predictor.preprocessor.feature_columns_
                    ]
                )[:, 1]
            else:
                st.info("Click the button to generate a drifted sample for monitoring.")

        if current_features is not None and current_scores is not None:
            reference_scores = predictor.model.predict_proba(
                reference_features.loc[:, predictor.preprocessor.feature_columns_]
            )[:, 1]
            try:
                drift_summary = build_drift_summary(
                    reference_features,
                    current_features,
                    reference_scores,
                    current_scores,
                )
            except (TypeError, ValueError) as error:
                st.error(f"Could not calculate drift: {error}")
            else:
                st.caption(
                    f"Comparing {len(reference_features):,} reference rows with "
                    f"{len(current_features):,} current rows. "
                    "TransactionAmt is measured on its model-preprocessed log scale."
                )

                def status_style(status: str) -> str:
                    if status == "No Drift (Healthy)":
                        return "background-color: #dcfce7; color: #166534; font-weight: 600"
                    if status == "Moderate Drift (Monitor)":
                        return "background-color: #fef3c7; color: #92400e; font-weight: 600"
                    return "background-color: #fee2e2; color: #991b1b; font-weight: 600"

                styled_summary = (
                    drift_summary.style
                    .format({"PSI": "{:.4f}"})
                    .map(status_style, subset=["Status"])
                )
                st.dataframe(styled_summary, width="stretch", hide_index=True)

                selected_feature = st.selectbox(
                    "Feature distribution",
                    [*DRIFT_FEATURES, FRAUD_PROBABILITY_FEATURE],
                )
                if selected_feature == FRAUD_PROBABILITY_FEATURE:
                    reference_values = np.asarray(reference_scores, dtype="float64")
                    current_values = np.asarray(current_scores, dtype="float64")
                else:
                    reference_values = pd.to_numeric(
                        reference_features[selected_feature], errors="coerce"
                    ).to_numpy(dtype="float64")
                    current_values = pd.to_numeric(
                        current_features[selected_feature], errors="coerce"
                    ).to_numpy(dtype="float64")

                reference_values = reference_values[np.isfinite(reference_values)]
                current_values = current_values[np.isfinite(current_values)]
                if reference_values.size == 0 or current_values.size == 0:
                    st.warning("This feature has no finite values to plot.")
                else:
                    shared_bins = np.histogram_bin_edges(
                        np.concatenate((reference_values, current_values)),
                        bins=20,
                    )
                    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
                    axes[0].hist(
                        reference_values,
                        bins=shared_bins,
                        density=True,
                        color="#2563eb",
                        alpha=0.8,
                    )
                    axes[0].set_title("Reference")
                    axes[1].hist(
                        current_values,
                        bins=shared_bins,
                        density=True,
                        color="#d13b50",
                        alpha=0.8,
                    )
                    axes[1].set_title("Current")
                    for axis in axes:
                        axis.set_xlabel(selected_feature)
                        axis.set_ylabel("Density")
                        axis.grid(axis="y", alpha=0.2)
                    figure.tight_layout()
                    st.pyplot(figure, clear_figure=True)
                    plt.close(figure)
