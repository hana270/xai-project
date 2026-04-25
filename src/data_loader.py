import pandas as pd
from src.config import DATA_PATH

def load_data():
    try:
        df = pd.read_csv(DATA_PATH)

        if df.empty:
            raise ValueError("Le fichier est vide ❌")

        print("Dataset chargé avec succès ✅")

    except Exception as e:
        print("Erreur chargement dataset :", e)
        exit()

    X = df.drop("target", axis=1)
    y = df["target"]

    return X, y