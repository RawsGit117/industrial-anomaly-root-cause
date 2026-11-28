# 1. Das Betriebssystem & Python holen
FROM python:3.12-slim

# 2. Arbeitsordner im Container festlegen
WORKDIR /app

# 3. Alle benötigten Bibliotheken installieren
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Code und die Daten reinpacken
COPY src/ ./src/
COPY data/ ./data/

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
