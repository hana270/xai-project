# ============================================================
#  preprocessing.py  —  Prétraitement & Split
# ============================================================
"""
Pipeline de prétraitement :
  1. Suppression des doublons
  2. Imputation des valeurs manquantes (médiane)
  3. Split stratifié train/test
  4. Normalisation StandardScaler (pour LIME)

Usage :
    from src.preprocessing import preprocess
    splits = preprocess(df)
    X_train, X_test, y_train, y_test = splits["raw"]
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.config import (
    FEATURE_NAMES, TARGET_NAME,
    TEST_SIZE, RANDOM_STATE, DATA_DIR,
)


def preprocess(df: pd.DataFrame) -> dict:
    """
    Nettoie et divise le dataset.

    Returns
    -------
    dict avec les clés :
      "raw"    → (X_train, X_test, y_train, y_test)         données brutes
      "scaled" → (X_train_sc, X_test_sc, y_train, y_test)   données normalisées
      "scaler" → objet StandardScaler ajusté
    """
    # 1. Doublons
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = n_before - len(df)
    if removed:
        print(f"  [PREP] {removed} doublon(s) supprimé(s)")

    # 2. Features / cible
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_NAME].copy()

    # 3. Imputation
    imputer = SimpleImputer(strategy="median")
    X_imp   = pd.DataFrame(imputer.fit_transform(X), columns=FEATURE_NAMES)

    # 4. Split stratifié
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_imp, y,
        test_size    = TEST_SIZE,
        stratify     = y,
        random_state = RANDOM_STATE,
    )
    X_tr = X_tr.reset_index(drop=True)
    X_te = X_te.reset_index(drop=True)
    y_tr = y_tr.reset_index(drop=True)
    y_te = y_te.reset_index(drop=True)

    # 5. Normalisation
    scaler    = StandardScaler()
    X_tr_sc   = pd.DataFrame(scaler.fit_transform(X_tr), columns=FEATURE_NAMES)
    X_te_sc   = pd.DataFrame(scaler.transform(X_te),     columns=FEATURE_NAMES)

    # Sauvegarde du dataset nettoyé
    clean = pd.concat([X_imp, y.reset_index(drop=True)], axis=1)
    clean.to_csv(DATA_DIR / "heart_clean.csv", index=False)

    print(f"  [PREP] ✓ Train : {len(X_tr)} patients | Test : {len(X_te)} patients")
    print(f"  [PREP] ✓ Données normalisées prêtes")

    return {
        "raw"    : (X_tr, X_te, y_tr, y_te),
        "scaled" : (X_tr_sc, X_te_sc, y_tr, y_te),
        "scaler" : scaler,
    }
