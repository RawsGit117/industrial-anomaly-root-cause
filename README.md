# Industrial Sensor Anomaly & Root-Cause Detection Pipeline

An end-to-end Machine Learning and Data Engineering pipeline that detects industrial machine failures from sensor telemetry and explains the root causes in real time using **SHAP (Explainable AI)**.

## Key Features
- **Automated Data Ingestion & Cleaning (`src/pipeline.py`):** Validates raw sensor telemetry, standardizes feature schemas, and handles missing values.
- **Imbalanced Failure Classification & XAI (`src/model.py`):** Trains a class-balanced Random Forest classifier on the AI4I 2020 Predictive Maintenance dataset and computes per-prediction SHAP feature contributions to identify root causes (e.g., mechanical overstrain vs. tool wear).
- **REST API (`src/api.py`):** Production-ready FastAPI service with Pydantic input validation and interactive OpenAPI/Swagger documentation.
- **Automated Testing (`tests/`):** Unit and integration tests using `pytest` to ensure data quality and prediction reliability.
- **Containerization (`Dockerfile`):** Ready-to-deploy Docker setup for reproducible execution across environments.
- **Interactive Engineering Dashboard (`app.py`):** Streamlit web interface enabling domain engineers to simulate live sensor telemetry and inspect real-time SHAP root-cause explanations visually.

## Interactive Dashboard Preview
![Anomaly Detection Dashboard](dashboard_preview.png)

To launch the interactive dashboard locally:
```bash
streamlit run app.py
```

## Quickstart

### Run Locally
