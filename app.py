"""Cognitive Cyber Threat Analytics - Streamlit dashboard.

Two Random Forest models: the first classifies the attack type, the
second predicts severity. Both feed a 0-100 risk score with a short
response playbook. Prediction logic lives in core.py; this file is
only the interface.

Run:  streamlit run app.py
"""

import json
import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import (
    FEATURES_ATTACK,
    INPUT_RANGES,
    LOGIN_STATUSES,
    PORTS,
    PROTOCOLS,
    SCENARIOS,
    incident_report,
    load_dataset,
    load_models,
    predict_event,
    sample_template,
    score_batch,
)

st.set_page_config(page_title="Cyber Threat Analytics", page_icon="🛡️", layout="wide")

# A bit of custom styling so it feels like a SOC console, not a form.
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; }
    .verdict-card {
        background: #111a2e; border: 1px solid #1e293b;
        border-left: 4px solid #2dd4bf; border-radius: 10px;
        padding: 14px 18px; margin-bottom: 10px;
    }
    .verdict-card .label { color: #94a3b8; font-size: 0.8rem;
        text-transform: uppercase; letter-spacing: 0.08em; }
    .verdict-card .value { color: #f1f5f9; font-size: 1.45rem;
        font-weight: 700; line-height: 1.25; }
    .verdict-card .sub { color: #94a3b8; font-size: 0.85rem; }
    div[data-testid="stMetric"] {
        background: #111a2e; border: 1px solid #1e293b;
        border-radius: 10px; padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=40, b=10),
    font=dict(color="#cbd5e1"),
)
SEVERITY_COLOURS = {"Low": "#2dd4bf", "Medium": "#fbbf24", "High": "#f87171"}


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_dataset():
    return load_dataset()


@st.cache_data
def get_metrics():
    path = os.path.join(os.path.dirname(__file__), "models", "metrics.json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    return None


def probability_chart(probabilities, title, colours=None):
    frame = pd.DataFrame({
        "Class": list(probabilities),
        "Probability %": [p * 100 for p in probabilities.values()],
    }).sort_values("Probability %")
    fig = px.bar(
        frame, x="Probability %", y="Class", orientation="h", title=title,
        text=frame["Probability %"].map(lambda v: f"{v:.1f}%"),
        color="Class" if colours else None,
        color_discrete_map=colours or {},
    )
    if not colours:
        fig.update_traces(marker_color="#2dd4bf")
    fig.update_traces(textposition="outside")
    fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=240,
                      xaxis_range=[0, 112])
    return fig


def risk_gauge(score, band):
    colour = {"Low": "#2dd4bf", "Medium": "#fbbf24",
              "High": "#fb923c", "Critical": "#f87171"}[band]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": "/100", "font": {"size": 34}},
        title={"text": f"Risk score - {band}"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": colour},
            "steps": [
                {"range": [0, 35], "color": "#134e4a"},
                {"range": [35, 55], "color": "#713f12"},
                {"range": [55, 75], "color": "#7c2d12"},
                {"range": [75, 100], "color": "#7f1d1d"},
            ],
        },
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=250)
    return fig


def verdict_card(label, value, sub):
    st.markdown(
        f'<div class="verdict-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


models = get_models()
dataset = get_dataset()
metrics = get_metrics()

with st.sidebar:
    st.title("🛡️ Threat Analytics")
    st.caption(
        "Two-stage ML pipeline: attack classification, then severity "
        "prediction, combined into a 0-100 risk score."
    )
    st.divider()
    st.subheader("Try a scenario")
    st.caption("Fills the Analyse tab with a typical example.")
    for name, values in SCENARIOS.items():
        if st.button(name, use_container_width=True):
            for feature, value in values.items():
                st.session_state[f"in_{feature}"] = value
            st.rerun()
    st.divider()
    st.subheader("Pipeline")
    if metrics:
        st.write(f"Attack model: **{metrics['attack_model']['accuracy'] * 100:.1f}%** test accuracy")
        st.write(f"Severity model: **{metrics['severity_model']['accuracy'] * 100:.1f}%** test accuracy")
        st.caption(f"Trained {metrics['trained_on']} on {metrics['dataset_rows']:,} rows. Details in Model Info.")
    st.caption(
        "Portfolio project by Varun Tej Kallaganti, ICFAI Tech Hyderabad. "
        "Trained on a prepared dataset - not live SOC telemetry."
    )

st.title("Cognitive Cyber Threat Analytics")
st.caption("Classify an event, predict its severity, and get a risk score with the first response steps.")

tab_analyse, tab_batch, tab_history, tab_model = st.tabs(
    ["🔍 Analyse Event", "📂 Batch Scoring", "📊 Historical Data", "🧠 Model Info"]
)

with tab_analyse:
    for feature, value in SCENARIOS["Typical traffic"].items():
        st.session_state.setdefault(f"in_{feature}", value)

    left, right = st.columns(2)
    with left:
        st.subheader("Network")
        traffic = st.slider("Traffic volume (requests/min)", INPUT_RANGES["Traffic_Volume"][0], INPUT_RANGES["Traffic_Volume"][1], step=INPUT_RANGES["Traffic_Volume"][2], key="in_Traffic_Volume")
        packet = st.slider("Average packet size (bytes)", INPUT_RANGES["Packet_Size"][0], INPUT_RANGES["Packet_Size"][1], step=INPUT_RANGES["Packet_Size"][2], key="in_Packet_Size")
        response = st.slider("Response time (seconds)", INPUT_RANGES["Response_Time"][0], INPUT_RANGES["Response_Time"][1], step=INPUT_RANGES["Response_Time"][2], key="in_Response_Time")
        port = st.selectbox("Destination port", PORTS, key="in_Destination_Port")
        protocol = st.selectbox("Protocol", PROTOCOLS, key="in_Protocol")
    with right:
        st.subheader("System & login")
        failed = st.slider("Failed login attempts", INPUT_RANGES["Failed_Login_Attempts"][0], INPUT_RANGES["Failed_Login_Attempts"][1], step=INPUT_RANGES["Failed_Login_Attempts"][2], key="in_Failed_Login_Attempts")
        cpu = st.slider("CPU usage (%)", INPUT_RANGES["CPU_Usage"][0], INPUT_RANGES["CPU_Usage"][1], step=INPUT_RANGES["CPU_Usage"][2], key="in_CPU_Usage")
        memory = st.slider("Memory usage (%)", INPUT_RANGES["Memory_Usage"][0], INPUT_RANGES["Memory_Usage"][1], step=INPUT_RANGES["Memory_Usage"][2], key="in_Memory_Usage")
        login = st.selectbox("Login status", LOGIN_STATUSES, key="in_Login_Status")

    event = {
        "Traffic_Volume": traffic, "Failed_Login_Attempts": failed,
        "Packet_Size": packet, "Response_Time": response,
        "CPU_Usage": cpu, "Memory_Usage": memory,
        "Destination_Port": port, "Protocol": protocol, "Login_Status": login,
    }

    if st.button("Analyse event", type="primary", use_container_width=True):
        prediction = predict_event(event, models)
        st.session_state["last_event"] = event
        st.session_state["last_prediction"] = prediction
        st.session_state.setdefault("history", []).append({
            "Time": datetime.now().strftime("%H:%M:%S"), **event,
            "Attack_Type": prediction["attack_type"],
            "Severity": prediction["severity"],
            "Risk_Score": prediction["risk_score"],
            "Risk_Band": prediction["risk_band"],
        })

    if "last_prediction" in st.session_state:
        event = st.session_state["last_event"]
        prediction = st.session_state["last_prediction"]
        st.divider()
        col1, col2, col3 = st.columns([1, 1, 1.2])
        with col1:
            verdict_card("Attack type", prediction["attack_type"],
                         f"{max(prediction['attack_probabilities'].values()) * 100:.1f}% model confidence")
        with col2:
            verdict_card("Severity", prediction["severity"],
                         f"{max(prediction['severity_probabilities'].values()) * 100:.1f}% model confidence")
        with col3:
            st.plotly_chart(risk_gauge(prediction["risk_score"], prediction["risk_band"]),
                            use_container_width=True)
        chart1, chart2 = st.columns(2)
        with chart1:
            st.plotly_chart(probability_chart(prediction["attack_probabilities"],
                                              "Stage 1 - attack-type probabilities"),
                            use_container_width=True)
        with chart2:
            st.plotly_chart(probability_chart(prediction["severity_probabilities"],
                                              "Stage 2 - severity probabilities", SEVERITY_COLOURS),
                            use_container_width=True)
        st.subheader(f"Response playbook - {prediction['attack_type']}")
        for step in prediction["playbook"]:
            st.markdown(f"- {step}")
        st.download_button("⬇ Download incident report (.md)",
                           incident_report(event, prediction),
                           file_name="incident_report.md", mime="text/markdown")

    if st.session_state.get("history"):
        st.divider()
        st.subheader("This session")
        history_frame = pd.DataFrame(st.session_state["history"])
        st.dataframe(history_frame, use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.download_button("⬇ Download session history (.csv)",
                               history_frame.to_csv(index=False),
                               file_name="session_history.csv", mime="text/csv")
        with col_b:
            if st.button("Clear history"):
                st.session_state["history"] = []
                st.rerun()

with tab_batch:
    st.subheader("Score a CSV of events")
    st.write("Upload a CSV with the nine input columns and every row gets an attack type, severity and risk score.")
    st.download_button("⬇ Download sample template (.csv)",
                       sample_template().to_csv(index=False),
                       file_name="sample_events.csv", mime="text/csv")
    uploaded = st.file_uploader("Event CSV", type="csv")
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read that CSV: {exc}")
            frame = None
        if frame is not None:
            results, error = score_batch(frame, models)
            if error:
                st.error(error)
                st.caption("Expected columns: " + ", ".join(FEATURES_ATTACK))
            else:
                st.success(f"Scored {len(results)} events.")
                summary = st.columns(3)
                summary[0].metric("Events", len(results))
                summary[1].metric("Average risk", f"{results['Risk_Score'].mean():.0f}/100")
                summary[2].metric("Critical / High",
                                  int(results["Risk_Band"].isin(["Critical", "High"]).sum()))
                counts = results["Predicted_Attack_Type"].value_counts()
                fig = px.bar(counts, title="Predicted attack types",
                             labels={"index": "Attack type", "value": "Events"})
                fig.update_traces(marker_color="#2dd4bf")
                fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=300)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(results, use_container_width=True)
                st.download_button("⬇ Download scored results (.csv)",
                                   results.to_csv(index=False),
                                   file_name="scored_events.csv", mime="text/csv")

with tab_history:
    st.subheader("Historical events")
    st.caption(f"{len(dataset):,} labelled events the models were trained on.")
    filter_cols = st.columns(3)
    attacks = filter_cols[0].multiselect("Attack type", sorted(dataset["Attack_Type"].unique()),
                                         default=sorted(dataset["Attack_Type"].unique()))
    severities = filter_cols[1].multiselect("Severity", ["Low", "Medium", "High"],
                                            default=["Low", "Medium", "High"])
    protocols = filter_cols[2].multiselect("Protocol", sorted(dataset["Protocol"].unique()),
                                           default=sorted(dataset["Protocol"].unique()))
    view = dataset[dataset["Attack_Type"].isin(attacks)
                   & dataset["Severity"].isin(severities)
                   & dataset["Protocol"].isin(protocols)]
    st.write(f"Showing **{len(view):,}** events.")
    if view.empty:
        st.warning("No events match those filters.")
    else:
        kpis = st.columns(4)
        kpis[0].metric("Events", f"{len(view):,}")
        kpis[1].metric("Average risk score", f"{view['Risk_Score'].mean():.0f}")
        kpis[2].metric("High severity", f"{(view['Severity'] == 'High').mean() * 100:.0f}%")
        kpis[3].metric("Avg failed logins", f"{view['Failed_Login_Attempts'].mean():.1f}")

        chart_a, chart_b = st.columns(2)
        with chart_a:
            grouped = view.groupby(["Attack_Type", "Severity"]).size().reset_index(name="Events")
            fig = px.bar(grouped, x="Attack_Type", y="Events", color="Severity",
                         color_discrete_map=SEVERITY_COLOURS,
                         title="Severity mix by attack type",
                         category_orders={"Severity": ["Low", "Medium", "High"]})
            fig.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig, use_container_width=True)
        with chart_b:
            proto = view["Protocol"].value_counts().reset_index()
            fig = px.pie(proto, names="Protocol", values="count",
                         title="Events by protocol", hole=0.45)
            fig.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig, use_container_width=True)

        chart_c, chart_d = st.columns(2)
        with chart_c:
            ports = view["Destination_Port"].astype(str).value_counts().reset_index()
            fig = px.bar(ports, x="Destination_Port", y="count",
                         title="Events by destination port")
            fig.update_traces(marker_color="#38bdf8")
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=320)
            st.plotly_chart(fig, use_container_width=True)
        with chart_d:
            averages = view.groupby("Attack_Type")[
                ["Traffic_Volume", "CPU_Usage", "Response_Time", "Failed_Login_Attempts"]
            ].mean().round(1)
            st.write("**Average signals per attack type**")
            st.dataframe(averages, use_container_width=True)

        numeric = view.select_dtypes("number")
        fig = px.imshow(numeric.corr().round(2), text_auto=True,
                        color_continuous_scale="Tealrose", zmin=-1, zmax=1,
                        title="How the numeric signals move together (correlation)")
        fig.update_layout(**PLOTLY_LAYOUT, height=420)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(view.head(200), use_container_width=True)
        st.download_button("⬇ Download filtered events (.csv)",
                           view.to_csv(index=False),
                           file_name="filtered_events.csv", mime="text/csv")

with tab_model:
    st.subheader("Model performance")
    if not metrics:
        st.warning("models/metrics.json is missing. Run `python train_model.py` to train the models and generate it.")
    else:
        st.caption(
            f"Measured on a held-out {metrics['test_size'] * 100:.0f}% test split of the "
            f"{metrics['dataset_rows']:,}-row dataset (trained {metrics['trained_on']}). "
            "The dataset is prepared/synthetic, so these numbers describe fit to that "
            "data, not live SOC performance."
        )
        for title, key in [("Stage 1 - attack type", "attack_model"),
                           ("Stage 2 - severity", "severity_model")]:
            info = metrics[key]
            st.markdown(f"### {title}")
            cols = st.columns(2)
            cols[0].metric("Accuracy", f"{info['accuracy'] * 100:.2f}%")
            cols[1].metric("Macro F1", f"{info['macro_f1'] * 100:.2f}%")
            report = pd.DataFrame(info["per_class"]).T
            report.columns = ["Precision", "Recall", "F1", "Support"]
            st.dataframe(report, use_container_width=True)
            importance = pd.DataFrame(info["feature_importance"])
            fig = px.bar(importance.sort_values("importance"),
                         x="importance", y="feature", orientation="h",
                         title="What the model relies on (feature importance)")
            fig.update_traces(marker_color="#2dd4bf")
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=320)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### How the pipeline works")
    st.markdown(
        "1. Nine event parameters go into a Random Forest that classifies the attack type (DDoS, Malware, Phishing, SQL Injection).\n"
        "2. A second Random Forest predicts severity (Low / Medium / High) from the same parameters plus the predicted attack type.\n"
        "3. The risk score starts from the severity tier and adds points for failed logins, traffic volume, slow responses and CPU load.\n"
        "4. Each attack type maps to a short response playbook."
    )
