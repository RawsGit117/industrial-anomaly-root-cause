from src.pipeline import load_and_clean_data
from src.model import explain_prediction


def test_data_cleaning():
    df = load_and_clean_data()
    assert not df.empty
    assert df.isnull().sum().sum() == 0
    assert "Torque_Nm" in df.columns


def test_anomaly_prediction_high_risk():
    critical_sample = {
        "Type": 0,
        "Air_temperature_K": 300.5,
        "Process_temperature_K": 310.2,
        "Rotational_speed_rpm": 1250,
        "Torque_Nm": 68.5,
        "Tool_wear_min": 215,
    }
    result = explain_prediction(critical_sample)
    assert result["is_anomaly"] is True
    assert result["failure_probability"] > 0.8
    assert "Torque_Nm" in result["root_cause_shap_values"]
