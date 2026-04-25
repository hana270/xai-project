# ============================================================
#  config.py  —  Configuration Centralisée
#  Projet : XAI System for Heart Disease Prediction
#  Auteurs : Étudiant1 & Étudiant2
#  Module  : Data Mining  |  2025-2026
# ============================================================
"""
Tous les chemins, paramètres et constantes du projet sont
définis ici. Modifier ce fichier suffit pour adapter le projet.
"""

from pathlib import Path

# ─── Chemins ────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data"
DB_DIR    = BASE_DIR / "database"
RES_DIR   = BASE_DIR / "results"
SHAP_DIR  = RES_DIR  / "shap"
LIME_DIR  = RES_DIR  / "lime"
COMP_DIR  = RES_DIR  / "comparison"
EDA_DIR   = RES_DIR  / "eda"

# Création automatique des dossiers manquants
for _d in [DATA_DIR, DB_DIR, SHAP_DIR, LIME_DIR, COMP_DIR, EDA_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── Fichiers ───────────────────────────────────────────────
DATA_PATH = DATA_DIR / "heart.csv"
DB_PATH   = DB_DIR  / "xai_results.db"

# ─── Paramètres ML ──────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20

# ─── Features du dataset Heart Disease (Cleveland) ──────────
FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal",
]

FEATURE_LABELS = {
    "age"     : "Âge (ans)",
    "sex"     : "Sexe (H/F)",
    "cp"      : "Douleur thoracique",
    "trestbps": "Pression artérielle",
    "chol"    : "Cholestérol",
    "fbs"     : "Glycémie > 120",
    "restecg" : "ECG repos",
    "thalach" : "FC maximale",
    "exang"   : "Angine d'effort",
    "oldpeak" : "Dépression ST",
    "slope"   : "Pente ST",
    "ca"      : "Vaisseaux colorés",
    "thal"    : "Thalassémie",
}

TARGET_NAME  = "target"
CLASS_NAMES  = ["Sain (0)", "Malade (1)"]

# ─── Hyperparamètres des modèles ────────────────────────────
RF_PARAMS = dict(
    n_estimators     = 300,
    max_depth        = 8,
    min_samples_split= 4,
    min_samples_leaf = 2,
    class_weight     = "balanced",
    random_state     = RANDOM_STATE,
)

XGB_PARAMS = dict(
    n_estimators  = 300,
    max_depth     = 5,
    learning_rate = 0.05,
    subsample     = 0.8,
    eval_metric   = "logloss",
    random_state  = RANDOM_STATE,
)

# ─── SHAP & LIME ────────────────────────────────────────────
SHAP_INSTANCES  = 5     # patients expliqués individuellement
LIME_INSTANCES  = [0, 1, 2]
LIME_N_FEATURES = 8
LIME_N_SAMPLES  = 3000

# ─── Palette graphique ──────────────────────────────────────
C = dict(
    navy   = "#0D1B2A",
    teal   = "#028090",
    mint   = "#02C39A",
    red    = "#E74C3C",
    orange = "#E67E22",
    purple = "#8E44AD",
    white  = "#FFFFFF",
    light  = "#F0F6F8",
    gray   = "#64748B",
    dark   = "#1E293B",
)

DPI = 150
