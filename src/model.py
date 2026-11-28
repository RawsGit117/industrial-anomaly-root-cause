import joblib
import pandas as pd
import shap
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.pipeline import load_and_clean_data, PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "data" / "rf_anomaly_model.joblib"

# Nur die echten Sensor- und Prozessdaten als Input nutzen (keine Fehler-Subtypen!)
FEATURE_COLS = [
    "Type",
    "Air_temperature_K",
    "Process_temperature_K",
    "Rotational_speed_rpm",
    "Torque_Nm",
    "Tool_wear_min",
]

def train_and_save_model() -> RandomForestClassifier:
    """Trainiert einen Random Forest zur Ausfallerkennung und speichert ihn ab."""
    df = load_and_clean_data()
    X = df[FEATURE_COLS]
    y = df["Machine_failure"]

    # Stratify sorgt dafür, dass das Verhältnis von Ausfällen in Train & Test gleich bleibt
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # class_weight='balanced' ist entscheidend, weil Ausfälle selten sind (~3,4 %)
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)

    # Bewertung auf ungesehenen Testdaten
    y_pred = model.predict(X_test)
    print("=== Modell-Performance auf Testdaten ===")
    print(classification_report(y_test, y_pred))

    # Modell speichern für spätere API-Nutzung
    joblib.dump(model, MODEL_PATH)
    print(f"Modell gespeichert unter: {MODEL_PATH}")
    return model

def explain_prediction(sample: dict) -> dict:
    """Sagt Ausfallwahrscheinlichkeit vorher und erklärt die Top-Ursachen via SHAP."""
    if not MODEL_PATH.exists():
        model = train_and_save_model()
    else:
        model = joblib.load(MODEL_PATH)

    input_df = pd.DataFrame([sample])[FEATURE_COLS]
    failure_prob = float(model.predict_proba(input_df)[0][1])

    # SHAP TreeExplainer berechnet den Einfluss jedes Sensors auf diese Einzelvorhersage
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    # Bei binärer Klassifikation SHAP-Werte für Klasse 1 (Ausfall) extrahieren
    if isinstance(shap_values, list):
        class1_shap = shap_values[1][0]
    else:
        class1_shap = shap_values[0, :, 1] if shap_values.ndim == 3 else shap_values[0]

    contributions = {
        feature: round(float(val), 4)
        for feature, val in zip(FEATURE_COLS, class1_shap)
    }
    # Sortieren nach stärkstem Treiber für einen Ausfall
    sorted_drivers = dict(
        sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    )

    return {
        "failure_probability": round(failure_prob, 4),
        "is_anomaly": failure_prob >= 0.5,
        "root_cause_shap_values": sorted_drivers,
    }

if __name__ == "__main__":
    train_and_save_model()

    # Testfall: Kritischer Zustand (hohes Drehmoment + hoher Werkzeugverschleiß)
    test_sensor_reading = {
        "Type": 0,
        "Air_temperature_K": 300.5,
        "Process_temperature_K": 310.2,
        "Rotational_speed_rpm": 1250,
        "Torque_Nm": 68.5,
        "Tool_wear_min": 215,
    }
    print("\n=== Live-Test: Ursachenanalyse für kritische Sensordaten ===")
    result = explain_prediction(test_sensor_reading)
    print(result)
