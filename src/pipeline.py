import pandas as pd
from pathlib import Path

# Findet automatisch den Hauptordner des Projekts (eine Ebene über 'src')
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sensor_data.csv"

def load_and_clean_data(filepath: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Lädt Sensordaten, prüft die Datenqualität und bereitet Features für ML vor."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden unter: {path}")

    df = pd.read_csv(path)

    # 1. Spaltennamen bereinigen
    df.columns = [
        col.replace(" [K]", "_K")
        .replace(" [rpm]", "_rpm")
        .replace(" [Nm]", "_Nm")
        .replace(" [min]", "_min")
        .replace(" ", "_")
        for col in df.columns
    ]

    # 2. Nicht benötigte ID-Spalten entfernen
    drop_cols = ["UDI", "Product_ID"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # 3. Kategorische Variable 'Type' (L, M, H) in Zahlen umwandeln
    if "Type" in df.columns:
        df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})

    # 4. Datenqualitäts-Check
    if df.isnull().sum().sum() > 0:
        df = df.dropna()

    return df

if __name__ == "__main__":
    clean_df = load_and_clean_data()
    print(f"Datensatz erfolgreich geladen: {clean_df.shape[0]} Zeilen, {clean_df.shape[1]} Spalten")
    print("\nErste 5 Zeilen:")
    print(clean_df.head())
    print("\nVerteilung Maschinenausfälle (Machine_failure):")
    print(clean_df["Machine_failure"].value_counts())
