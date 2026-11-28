from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.model import explain_prediction

app = FastAPI(
    title="Industrial Sensor Anomaly & Root-Cause API",
    description="Erkennt Maschinenanomalien in Echtzeit und erklärt die Hauptursachen mittels SHAP.",
    version="1.0.0",
)


class SensorReading(BaseModel):
    Type: int = Field(..., ge=0, le=2, description="0=Low, 1=Medium, 2=High")
    Air_temperature_K: float = Field(..., example=300.5)
    Process_temperature_K: float = Field(..., example=310.2)
    Rotational_speed_rpm: int = Field(..., example=1250)
    Torque_Nm: float = Field(..., example=68.5)
    Tool_wear_min: int = Field(..., example=215)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict_anomaly(reading: SensorReading):
    return explain_prediction(reading.model_dump())
