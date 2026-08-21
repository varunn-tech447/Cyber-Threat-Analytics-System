import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Cyber Threat Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS
# ============================================================

MODEL_DIR = "models"
DATASET_PATH = os.path.join(
    "dataset",
    "cyber_threat_dataset_8000.csv"
)

ATTACK_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "attack_model.pkl"
)

SEVERITY_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "severity_model.pkl"
)

ENCODERS_PATH = os.path.join(
    MODEL_DIR,
    "encoders.pkl"
)

FEATURES_ATTACK_PATH = os.path.join(
    MODEL_DIR,
    "features_attack.pkl"
)

FEATURES_SEVERITY_PATH = os.path.join(
    MODEL_DIR,
    "features_severity.pkl"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.6rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        opacity: 0.75;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }

    .dashboard-card {
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        min-height: 105px;
    }

    .card-title {
        font-size: 0.9rem;
        opacity: 0.7;
        margin-bottom: 8px;
    }

    .card-value {
        font-size: 1.25rem;
        font-weight: 650;
    }

    .small-note {
        font-size: 0.85rem;
        opacity: 0.7;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():

    required_files = [
        ATTACK_MODEL_PATH,
        SEVERITY_MODEL_PATH,
        ENCODERS_PATH,
        FEATURES_ATTACK_PATH,
        FEATURES_SEVERITY_PATH
    ]

    missing_files = [
        file
        for file in required_files
        if not os.path.exists(file)
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required model files are missing:\n\n"
            + "\n".join(missing_files)
            + "\n\nPlease run train_model.py first."
        )

    attack_model = joblib.load(
        ATTACK_MODEL_PATH
    )

    severity_model = joblib.load(
        SEVERITY_MODEL_PATH
    )

    encoders = joblib.load(
        ENCODERS_PATH
    )

    features_attack = joblib.load(
        FEATURES_ATTACK_PATH
    )

    features_severity = joblib.load(
        FEATURES_SEVERITY_PATH
    )

    return (
        attack_model,
        severity_model,
        encoders,
        features_attack,
        features_severity
    )


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():

    if not os.path.exists(DATASET_PATH):
        return None

    return pd.read_csv(DATASET_PATH)


# ============================================================
# INITIALIZATION
# ============================================================

try:

    (
        attack_model,
        severity_model,
        encoders,
        features_attack,
        features_severity
    ) = load_models()

except Exception as error:

    st.error(
        f"Unable to load the trained models.\n\n{error}"
    )

    st.stop()


df = load_dataset()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ Cyber Threat Analytics Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Machine Learning Based Cyber Threat Detection,
    Attack Classification and Severity Analysis
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🛡️ System Status")

    st.success("Attack model loaded")
    st.success("Severity model loaded")

    if df is not None:
        st.info(
            f"Dataset records: {len(df):,}"
        )
    else:
        st.warning(
            "Historical dataset unavailable"
        )

    st.divider()

    st.subheader("Model Pipeline")

    st.write(
        """
        **Stage 1**

        Telemetry  
        ↓  
        Attack Type

        **Stage 2**

        Telemetry + Attack Type  
        ↓  
        Severity
        """
    )

    st.divider()

    st.caption(
        "Models are trained offline and loaded for inference."
    )


# ============================================================
# DASHBOARD STATUS CARDS
# ============================================================

card1, card2, card3, card4 = st.columns(4)

with card1:

    st.markdown(
        """
        <div class="dashboard-card">
            <div class="card-title">Attack Model</div>
            <div class="card-value">Random Forest</div>
        </div>
        """,
        unsafe_allow_html=True
    )


with card2:

    st.markdown(
        """
        <div class="dashboard-card">
            <div class="card-title">Severity Model</div>
            <div class="card-value">Random Forest</div>
        </div>
        """,
        unsafe_allow_html=True
    )


with card3:

    st.markdown(
        """
        <div class="dashboard-card">
            <div class="card-title">Training Records</div>
            <div class="card-value">8,000</div>
        </div>
        """,
        unsafe_allow_html=True
    )


with card4:

    st.markdown(
        """
        <div class="dashboard-card">
            <div class="card-title">Evaluation Split</div>
            <div class="card-value">80 / 20</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Threat Evaluation",
        "📊 Historical Analytics",
        "📈 Model Information"
    ]
)


# ============================================================
# TAB 1 — THREAT EVALUATION
# ============================================================

with tab1:

    st.markdown(
        '<div class="section-title">Threat Evaluation</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter network and system telemetry to classify "
        "the suspected cyber threat."
    )

    left, right = st.columns(2)


    # --------------------------------------------------------
    # NETWORK PARAMETERS
    # --------------------------------------------------------

    with left:

        st.subheader("🌐 Network Parameters")

        traffic_volume = st.number_input(
            "Traffic Volume",
            min_value=0.0,
            value=0.0,
            step=100.0
        )

        packet_size = st.number_input(
            "Packet Size",
            min_value=0.0,
            value=0.0,
            step=50.0
        )

        response_time = st.number_input(
            "Response Time",
            min_value=0.0,
            value=0.0,
            step=0.1
        )

        destination_port = st.number_input(
            "Destination Port",
            min_value=0,
            max_value=65535,
            value=0,
            step=1
        )

        protocol = st.selectbox(
            "Protocol",
            [
                "Unknown",
                "TCP",
                "UDP",
                "HTTP",
                "HTTPS"
            ]
        )


    # --------------------------------------------------------
    # SYSTEM PARAMETERS
    # --------------------------------------------------------

    with right:

        st.subheader("💻 System Parameters")

        failed_login_attempts = st.number_input(
            "Failed Login Attempts",
            min_value=0,
            value=0,
            step=1
        )

        cpu_usage = st.number_input(
            "CPU Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0
        )

        memory_usage = st.number_input(
            "Memory Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0
        )

        login_status = st.selectbox(
            "Login Status",
            [
                "Unknown",
                "Success",
                "Failed"
            ]
        )

        known_attack = st.selectbox(
            "Known Attack Type",
            [
                "Unknown",
                "DDoS",
                "Malware",
                "Phishing",
                "SQL Injection"
            ]
        )


    st.divider()


    analyze = st.button(
        "🔍 ANALYZE THREAT",
        type="primary",
        width="stretch"
    )


    # ========================================================
    # ANALYSIS
    # ========================================================

    if analyze:

        # ----------------------------------------------------
        # HANDLE UNKNOWN CATEGORICAL VALUES
        # ----------------------------------------------------

        if protocol == "Unknown":
            protocol = "TCP"

        if login_status == "Unknown":
            login_status = "Failed"


        # ----------------------------------------------------
        # ENCODE CATEGORICAL VARIABLES
        # ----------------------------------------------------

        try:

            protocol_encoded = encoders[
                "Protocol"
            ].transform(
                [protocol]
            )[0]

            login_encoded = encoders[
                "Login_Status"
            ].transform(
                [login_status]
            )[0]

        except Exception as error:

            st.error(
                f"Input encoding error: {error}"
            )

            st.stop()


        # ----------------------------------------------------
        # STAGE 1 INPUT
        # ----------------------------------------------------

        attack_input = pd.DataFrame(
            [[
                traffic_volume,
                failed_login_attempts,
                packet_size,
                response_time,
                cpu_usage,
                memory_usage,
                destination_port,
                protocol_encoded,
                login_encoded
            ]],
            columns=features_attack
        )


        # ----------------------------------------------------
        # STAGE 1 — ATTACK TYPE
        # ----------------------------------------------------

        if known_attack == "Unknown":

            attack_encoded_prediction = (
                attack_model.predict(
                    attack_input
                )[0]
            )

            attack_prediction = encoders[
                "Attack_Type"
            ].inverse_transform(
                [attack_encoded_prediction]
            )[0]

            if hasattr(
                attack_model,
                "predict_proba"
            ):

                attack_probabilities = (
                    attack_model.predict_proba(
                        attack_input
                    )[0]
                )

                attack_confidence = (
                    max(attack_probabilities) * 100
                )

            else:

                attack_confidence = None

        else:

            attack_prediction = known_attack
            attack_confidence = 100.0


        # ----------------------------------------------------
        # ENCODE PREDICTED ATTACK
        # ----------------------------------------------------

        attack_encoded = encoders[
            "Attack_Type"
        ].transform(
            [attack_prediction]
        )[0]


        # ----------------------------------------------------
        # STAGE 2 INPUT
        # ----------------------------------------------------

        severity_input = pd.DataFrame(
            [[
                traffic_volume,
                failed_login_attempts,
                packet_size,
                response_time,
                cpu_usage,
                memory_usage,
                destination_port,
                protocol_encoded,
                login_encoded,
                attack_encoded
            ]],
            columns=features_severity
        )


        # ----------------------------------------------------
        # STAGE 2 — SEVERITY
        # ----------------------------------------------------

        severity_encoded_prediction = (
            severity_model.predict(
                severity_input
            )[0]
        )

        severity_prediction = encoders[
            "Severity"
        ].inverse_transform(
            [severity_encoded_prediction]
        )[0]


        if hasattr(
            severity_model,
            "predict_proba"
        ):

            severity_probabilities = (
                severity_model.predict_proba(
                    severity_input
                )[0]
            )

            severity_confidence = (
                max(severity_probabilities) * 100
            )

        else:

            severity_confidence = None


        # ====================================================
        # RISK SCORE
        # ====================================================

        severity_base_score = {
            "Low": 25,
            "Medium": 60,
            "High": 90
        }

        risk_score = severity_base_score.get(
            severity_prediction,
            50
        )


        # Contextual adjustments

        if cpu_usage >= 90:
            risk_score += 4

        elif cpu_usage >= 80:
            risk_score += 2


        if memory_usage >= 90:
            risk_score += 3

        elif memory_usage >= 80:
            risk_score += 2


        if failed_login_attempts >= 20:
            risk_score += 4

        elif failed_login_attempts >= 10:
            risk_score += 2


        if traffic_volume >= 4000:
            risk_score += 3

        elif traffic_volume >= 2500:
            risk_score += 2


        risk_score = min(
            risk_score,
            100
        )


        # ====================================================
        # RESULTS
        # ====================================================

        st.divider()

        st.markdown(
            '<div class="section-title">Threat Assessment</div>',
            unsafe_allow_html=True
        )


        result1, result2, result3 = st.columns(3)


        with result1:

            st.metric(
                "Predicted Attack",
                attack_prediction
            )


        with result2:

            st.metric(
                "Threat Severity",
                severity_prediction
            )


        with result3:

            st.metric(
                "Risk Score",
                f"{risk_score}/100"
            )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        confidence1, confidence2 = st.columns(2)


        with confidence1:

            if attack_confidence is not None:

                st.write(
                    f"Attack Classification Confidence: "
                    f"**{attack_confidence:.2f}%**"
                )

                st.progress(
                    min(
                        attack_confidence / 100,
                        1.0
                    )
                )


        with confidence2:

            if severity_confidence is not None:

                st.write(
                    f"Severity Classification Confidence: "
                    f"**{severity_confidence:.2f}%**"
                )

                st.progress(
                    min(
                        severity_confidence / 100,
                        1.0
                    )
                )


        # ====================================================
        # SECURITY RESPONSE
        # ====================================================

        st.markdown(
            '<div class="section-title">Security Response</div>',
            unsafe_allow_html=True
        )


        if severity_prediction == "High":

            st.error(
                """
                ### 🚨 HIGH PRIORITY THREAT

                Recommended actions:

                - Isolate affected systems where appropriate.
                - Investigate suspicious network traffic.
                - Review authentication and access logs.
                - Escalate the incident to the security team.
                - Preserve relevant evidence.
                """
            )


        elif severity_prediction == "Medium":

            st.warning(
                """
                ### ⚠️ MEDIUM PRIORITY THREAT

                Recommended actions:

                - Monitor the affected system.
                - Review recent authentication activity.
                - Inspect related network traffic.
                - Apply appropriate security controls.
                - Continue investigation for escalation indicators.
                """
            )


        else:

            st.info(
                """
                ### ℹ️ LOW PRIORITY THREAT

                Recommended actions:

                - Continue monitoring.
                - Review the event during routine analysis.
                - Maintain normal security controls.
                - Investigate if related indicators increase.
                """
            )


        # ====================================================
        # RESOURCE WARNINGS
        # ====================================================

        if cpu_usage >= 90:

            st.warning(
                "⚠️ Severe CPU utilization detected. "
                "Investigate possible resource exhaustion "
                "or abnormal workload."
            )

        elif cpu_usage >= 80:

            st.info(
                "Elevated CPU utilization detected."
            )


        if memory_usage >= 90:

            st.warning(
                "⚠️ High memory utilization detected."
            )


        # ====================================================
        # INCIDENT REPORT
        # ====================================================

        report = f"""
CYBER THREAT ANALYTICS
INCIDENT REPORT
=========================================

Generated:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


THREAT ASSESSMENT
-----------------------------------------
Predicted Attack Type : {attack_prediction}
Predicted Severity    : {severity_prediction}
Risk Score            : {risk_score}/100


MODEL CONFIDENCE
-----------------------------------------
Attack Classification  : {
    f"{attack_confidence:.2f}%"
    if attack_confidence is not None
    else "N/A"
}

Severity Classification: {
    f"{severity_confidence:.2f}%"
    if severity_confidence is not None
    else "N/A"
}


OBSERVED PARAMETERS
-----------------------------------------
Traffic Volume          : {traffic_volume}
Failed Login Attempts   : {failed_login_attempts}
Packet Size             : {packet_size}
Response Time           : {response_time}
CPU Usage               : {cpu_usage}%
Memory Usage            : {memory_usage}%
Destination Port        : {destination_port}
Protocol                : {protocol}
Login Status            : {login_status}


RECOMMENDED RESPONSE
-----------------------------------------
Review the predicted attack classification
and severity.

Apply appropriate incident response
procedures.

Investigate supporting network and system
evidence.

Escalate high-priority incidents according
to organizational procedures.


DISCLAIMER
-----------------------------------------
This dashboard provides machine-learning-based
analytical support and recommendations.

It is not a replacement for professional
security monitoring or incident response.
"""


        st.download_button(
            label="📄 Download Incident Report",
            data=report,
            file_name="cyber_threat_incident_report.txt",
            mime="text/plain",
            width="stretch"
        )


# ============================================================
# TAB 2 — HISTORICAL ANALYTICS
# ============================================================

with tab2:

    st.markdown(
        '<div class="section-title">Historical Threat Analytics</div>',
        unsafe_allow_html=True
    )


    if df is None:

        st.error(
            "Historical dataset could not be loaded."
        )

    else:

        total_records = len(df)

        attack_count = df[
            "Attack_Type"
        ].nunique()

        severity_count = df[
            "Severity"
        ].nunique()


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        m1, m2, m3 = st.columns(3)


        with m1:

            st.metric(
                "Total Records",
                f"{total_records:,}"
            )


        with m2:

            st.metric(
                "Attack Categories",
                attack_count
            )


        with m3:

            st.metric(
                "Severity Categories",
                severity_count
            )


        st.divider()


        # ----------------------------------------------------
        # FILTERS
        # ----------------------------------------------------

        st.subheader("🔎 Historical Filters")


        filter1, filter2, filter3 = st.columns(3)


        with filter1:

            attack_options = sorted(
                df[
                    "Attack_Type"
                ]
                .dropna()
                .unique()
                .tolist()
            )

            selected_attacks = st.multiselect(
                "Attack Type",
                attack_options,
                default=attack_options
            )


        with filter2:

            severity_options = sorted(
                df[
                    "Severity"
                ]
                .dropna()
                .unique()
                .tolist()
            )

            selected_severity = st.multiselect(
                "Severity",
                severity_options,
                default=severity_options
            )


        with filter3:

            min_cpu = st.slider(
                "Minimum CPU Usage",
                min_value=float(
                    df["CPU_Usage"].min()
                ),
                max_value=float(
                    df["CPU_Usage"].max()
                ),
                value=float(
                    df["CPU_Usage"].min()
                )
            )


        # ----------------------------------------------------
        # FILTER DATA
        # ----------------------------------------------------

        filtered_df = df[
            df["Attack_Type"].isin(
                selected_attacks
            )
            &
            df["Severity"].isin(
                selected_severity
            )
            &
            (
                df["CPU_Usage"] >= min_cpu
            )
        ]


        st.write(
            f"Showing **{len(filtered_df):,}** "
            f"of **{len(df):,}** records."
        )


        # ----------------------------------------------------
        # DATA TABLE
        # ----------------------------------------------------

        st.dataframe(
            filtered_df,
            width="stretch",
            height=400
        )


        # ----------------------------------------------------
        # ATTACK DISTRIBUTION
        # ----------------------------------------------------

        st.subheader(
            "Attack Type Distribution"
        )


        attack_distribution = (
            filtered_df[
                "Attack_Type"
            ]
            .value_counts()
        )


        if not attack_distribution.empty:

            st.bar_chart(
                attack_distribution
            )

        else:

            st.info(
                "No records match the selected filters."
            )


        # ----------------------------------------------------
        # SEVERITY DISTRIBUTION
        # ----------------------------------------------------

        st.subheader(
            "Severity Distribution"
        )


        severity_distribution = (
            filtered_df[
                "Severity"
            ]
            .value_counts()
        )


        if not severity_distribution.empty:

            st.bar_chart(
                severity_distribution
            )

        else:

            st.info(
                "No severity data available."
            )


# ============================================================
# TAB 3 — MODEL INFORMATION
# ============================================================

with tab3:

    st.markdown(
        '<div class="section-title">Model Information</div>',
        unsafe_allow_html=True
    )


    st.write(
        """
        The application uses a two-stage Random Forest
        classification pipeline.
        """
    )


    model1, model2 = st.columns(2)


    # --------------------------------------------------------
    # ATTACK MODEL
    # --------------------------------------------------------

    with model1:

        st.subheader(
            "Stage 1 — Attack Classification"
        )

        st.write(
            """
            Predicts the likely attack category from
            network and system telemetry.
            """
        )

        st.write(
            "**Algorithm:** Random Forest"
        )

        st.write(
            "**Training samples:** 6,400"
        )

        st.write(
            "**Testing samples:** 1,600"
        )

        st.write(
            "**Features:** 9"
        )

        st.write(
            "**Classes:** DDoS, Malware, Phishing, SQL Injection"
        )


    # --------------------------------------------------------
    # SEVERITY MODEL
    # --------------------------------------------------------

    with model2:

        st.subheader(
            "Stage 2 — Severity Classification"
        )

        st.write(
            """
            Predicts threat severity using the observed
            telemetry together with the attack classification.
            """
        )

        st.write(
            "**Algorithm:** Random Forest"
        )

        st.write(
            "**Training samples:** 6,400"
        )

        st.write(
            "**Testing samples:** 1,600"
        )

        st.write(
            "**Features:** 10"
        )

        st.write(
            "**Classes:** High, Medium, Low"
        )


    st.divider()


    # ========================================================
    # TRAINING RESULTS
    # ========================================================

    st.subheader(
        "Training Evaluation"
    )


    evaluation1, evaluation2 = st.columns(2)


    with evaluation1:

        st.metric(
            "Attack Type Accuracy",
            "100.00%"
        )

        st.metric(
            "Attack Type Macro F1",
            "100.00%"
        )


    with evaluation2:

        st.metric(
            "Severity Accuracy",
            "93.81%"
        )

        st.metric(
            "Severity Macro F1",
            "93.23%"
        )


    st.divider()


    # ========================================================
    # DATASET CHARACTERISTICS
    # ========================================================

    st.subheader(
        "Dataset Characteristics"
    )


    if df is not None:

        info1, info2, info3 = st.columns(3)


        with info1:

            st.metric(
                "Records",
                f"{len(df):,}"
            )


        with info2:

            st.metric(
                "Input Features",
                "11"
            )


        with info3:

            st.metric(
                "Missing Values",
                int(
                    df.isnull()
                    .sum()
                    .sum()
                )
            )


        st.write(
            "Attack type distribution:"
        )

        attack_summary = (
            df["Attack_Type"]
            .value_counts()
            .rename_axis("Attack Type")
            .reset_index(
                name="Records"
            )
        )

        st.dataframe(
            attack_summary,
            width="stretch",
            hide_index=True
        )


    st.info(
        """
        **Dataset note**

        The dataset used for this project is structured/
        synthetic data with strongly separated attack-specific
        feature distributions.

        Therefore, the reported evaluation performance should
        not be interpreted as equivalent to performance on
        noisy real-world network traffic.
        """
    )


    st.warning(
        """
        **Security note**

        This application is an analytical and educational
        decision-support system. Predictions should be
        validated against additional network, endpoint,
        authentication and threat-intelligence evidence
        before taking security actions.
        """
    )


    st.caption(
        "Cyber Threat Analytics Dashboard • "
        "Machine Learning Threat Detection"
    )