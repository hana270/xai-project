#!/usr/bin/env python3
# ============================================================
#  main.py  —  Point d'entrée principal
#  XAI System for Heart Disease Prediction
#  SHAP + LIME + SQLite + Random Forest + XGBoost
# ============================================================
"""
LANCEMENT :
    python main.py

STRUCTURE DES RÉSULTATS :
    results/
    ├── eda/        → Analyse exploratoire (distributions, corrélations)
    ├── shap/       → 5 graphiques SHAP (summary, importance, waterfall...)
    ├── lime/       → 3 graphiques LIME (individuel, résumé, heatmap)
    └── comparison/ → Évaluation modèles + Dashboard final
    database/
    └── xai_results.db  → SQLite avec toutes les métriques
"""

import sys
from pathlib import Path

# Ajout du chemin racine pour les imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.database     import Database
from src.data_loader  import load_data, eda_report, get_X_y
from src.preprocessing import preprocess
from src.model_trainer import train_and_evaluate
from src.shap_explainer import run_shap
from src.lime_explainer import run_lime
from src.visualizer    import build_dashboard

from src.data_loader import load_data, eda_report, get_X_y, clean_data
df = load_data()

# ✅ Nettoyage des données
df = clean_data(df)

# ✅ Sauvegarde dataset propre
df.to_csv("data/heart_clean.csv", index=False)
print("  [DATA] ✓ Dataset nettoyé sauvegardé (heart_clean.csv)")
df.to_csv("data/heart_clean.csv", index=False)

def banner():
    print("\n" + "═" * 62)
    print("  🧠  XAI SYSTEM — Explainable AI")
    print("  Heart Disease Prediction | SHAP + LIME")
    print("  Data Mining 2025-2026")
    print("═" * 62 + "\n")


def main():
    banner()

    # ── Étape 1 : Base de données ────────────────────────
    print("📦  ÉTAPE 1 — Initialisation base de données SQLite")
    print("─" * 50)
    db = Database()

    # ── Étape 2 : Chargement des données ─────────────────
    print("\n📂  ÉTAPE 2 — Chargement du dataset Heart Disease")
    print("─" * 50)
    df = load_data()

    # ── Étape 3 : Analyse exploratoire (EDA) ─────────────
    print("\n🔍  ÉTAPE 3 — Analyse Exploratoire (EDA)")
    print("─" * 50)
    eda_report(df)

    # ── Étape 4 : Prétraitement ───────────────────────────
    print("\n⚙️   ÉTAPE 4 — Prétraitement & Split Train/Test")
    print("─" * 50)
    splits    = preprocess(df)
    X_tr, X_te, y_tr, y_te = splits["raw"]

    # ── Étape 5 : Entraînement des modèles ───────────────
    print("\n🤖  ÉTAPE 5 — Entraînement & Évaluation (RF + XGBoost)")
    print("─" * 50)
    models, metrics = train_and_evaluate(X_tr, X_te, y_tr, y_te)

    # Sauvegarde des métriques en base de données
    for key, m in metrics.items():
        db.save_model_result(
            m["name"], m["acc"], m["auc"], m["f1"],
            n_train=len(X_tr), n_test=len(X_te),
        )

    # ── Étape 6 : SHAP ───────────────────────────────────
    print("\n🔬  ÉTAPE 6 — Analyse SHAP (TreeExplainer)")
    print("─" * 50)
    shap_data = run_shap(models, X_tr, X_te, y_te, db=db)

    # ── Étape 7 : LIME ───────────────────────────────────
    print("\n🔬  ÉTAPE 7 — Analyse LIME (TabularExplainer)")
    print("─" * 50)
    lime_data = run_lime(models["rf"], X_tr, X_te, y_te, db=db)

    # ── Étape 8 : Dashboard final ─────────────────────────
    print("\n📊  ÉTAPE 8 — Construction du Dashboard Final")
    print("─" * 50)
    build_dashboard(shap_data, lime_data, metrics, X_te, y_te)

    # ── Résumé base de données ────────────────────────────
    print("\n🗄️   BASE DE DONNÉES — Résumé final")
    print("─" * 50)
    db.print_summary()

    # ── Récapitulatif des fichiers générés ────────────────
    print("\n" + "═" * 62)
    print("  ✅  PROJET TERMINÉ — Fichiers générés :")
    print("═" * 62)
    from src.config import RES_DIR, DB_DIR
    all_files = sorted(RES_DIR.rglob("*.png"))
    for f in all_files:
        print(f"  📸  {f.relative_to(RES_DIR.parent)}")
    db_file = DB_DIR / "xai_results.db"
    print(f"  🗄️   {db_file.relative_to(DB_DIR.parent.parent)}")
    print("═" * 62 + "\n")


if __name__ == "__main__":
    main()

