import pandas as pd
import streamlit as st
from src.model import explain_prediction

st.set_page_config(
    page_title="Industrial Anomaly & Root-Cause Analyzer",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ Industrial Sensor Anomaly & Root-Cause Analyzer")
st.markdown(
    "Echtzeit-Überwachung von Maschinensensoren inklusive automatischer **SHAP-Ursachenanalyse** (Explainable AI)."
)

# --- Linke Seitenleiste: Live-Sensordaten einstellen ---
st.sidebar.header("🎛️ Live-Sensorwerte simulieren")

machine_type = st.sidebar.selectbox(
    "Produktqualität (Type)",
    options=[0, 1, 2],
    format_func=lambda x: {0: "Low (L)", 1: "Medium (M)", 2: "High (H)"}[x],
)
air_temp = st.sidebar.slider("Lufttemperatur [K]", 295.0, 305.0, 300.5, step=0.1)
process_temp = st.sidebar.slider("Prozesstemperatur [K]", 305.0, 315.0, 310.2, step=0.1)
rpm = st.sidebar.slider("Drehzahl [rpm]", 1100, 2900, 1250, step=10)
torque = st.sidebar.slider("Drehmoment [Nm]", 3.0, 80.0, 68.5, step=0.5)
tool_wear = st.sidebar.slider("Werkzeugverschleiß [min]", 0, 260, 215, step=5)

sample = {
    "Type": machine_type,
    "Air_temperature_K": air_temp,
    "Process_temperature_K": process_temp,
    "Rotational_speed_rpm": rpm,
    "Torque_Nm": torque,
    "Tool_wear_min": tool_wear,
}

# --- Vorhersage & SHAP-Berechnung ---
result = explain_prediction(sample)
prob = result["failure_probability"]
shap_dict = result["root_cause_shap_values"]

# --- Hauptbereich: Status & Balkendiagramm ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 Systemzustand")
    st.metric(label="Ausfallwahrscheinlichkeit", value=f"{prob * 100:.1f} %")

    if result["is_anomaly"]:
        top_cause = next(iter(shap_dict))
        st.error(f"🚨 **ANOMALIE ERKANNT!**\n\nHauptursache: **{top_cause}**")
    else:
        st.success("✅ **Normalbetrieb**\n\nAlle Sensorwerte im unkritischen Bereich.")

with col2:
    st.subheader("🔍 SHAP-Ursachenanalyse (Einfluss auf Ausfallrisiko)")
    shap_df = pd.DataFrame(
        {
            "Sensor / Feature": list(shap_dict.keys()),
            "SHAP-Wert (Risiko-Treiber)": list(shap_dict.values()),
        }
    ).set_index("Sensor / Feature")

    st.bar_chart(shap_df)
    st.caption(
        "Positive Werte (+) erhöhen das Ausfallrisiko, negative Werte (-) wirken stabilisierend."
    )
