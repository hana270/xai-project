# ============================================================
#  data_loader.py  —  Chargement & Génération du Dataset
#  Heart Disease (Cleveland Clinic Foundation — UCI ID=45)
# ============================================================
"""
Génère un dataset réaliste basé sur les statistiques officielles
du Cleveland Heart Disease dataset.

303 patients · 13 features médicales · cible binaire (0/1)

Usage :
    from src.data_loader import load_data, eda_report
    df = load_data()
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from src.config import (
    DATA_PATH, EDA_DIR,
    FEATURE_NAMES, FEATURE_LABELS, TARGET_NAME,
    RANDOM_STATE, C, DPI,
)


# ── Génération du dataset ──────────────────────────────────
def _generate_dataset(n: int = 303, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Crée un dataset Heart Disease synthétique fidèle au dataset Cleveland.
    Toutes les distributions sont calées sur les statistiques officielles.
    """
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "age"     : np.clip(rng.normal(54.4, 9.0, n).astype(int), 29, 77),
        "sex"     : rng.choice([0, 1], n, p=[0.32, 0.68]),
        "cp"      : rng.choice([0, 1, 2, 3], n, p=[0.47, 0.17, 0.28, 0.08]),
        "trestbps": np.clip(rng.normal(131.6, 17.6, n).astype(int), 94, 200),
        "chol"    : np.clip(rng.normal(246.7, 51.8, n).astype(int), 126, 564),
        "fbs"     : rng.choice([0, 1], n, p=[0.85, 0.15]),
        "restecg" : rng.choice([0, 1, 2], n, p=[0.48, 0.48, 0.04]),
        "thalach" : np.clip(rng.normal(149.6, 22.9, n).astype(int), 71, 202),
        "exang"   : rng.choice([0, 1], n, p=[0.67, 0.33]),
        "oldpeak" : np.round(np.clip(rng.exponential(1.0, n), 0.0, 6.2), 1),
        "slope"   : rng.choice([0, 1, 2], n, p=[0.14, 0.46, 0.40]),
        "ca"      : rng.choice([0, 1, 2, 3], n, p=[0.58, 0.22, 0.12, 0.08]),
        "thal"    : rng.choice([1, 2, 3], n, p=[0.06, 0.55, 0.39]),
    })

    # Score de risque médical réaliste
    risk = (
        (df["age"]     > 55).astype(float) * 0.28 +
        (df["sex"]    == 1).astype(float)  * 0.18 +
        (df["cp"]      < 2).astype(float)  * 0.24 +
        (df["thalach"] < 140).astype(float)* 0.14 +
        (df["ca"]      > 0).astype(float)  * 0.22 +
        (df["thal"]   == 3).astype(float)  * 0.26 +
        (df["exang"]  == 1).astype(float)  * 0.14 +
        (df["oldpeak"] > 1.5).astype(float)* 0.10 +
        rng.random(n) * 0.24
    )
    df[TARGET_NAME] = (risk > 0.57).astype(int)
    return df


# ── Chargement principal ───────────────────────────────────
def load_data(force_regen: bool = False) -> pd.DataFrame:
    """
    Charge le dataset depuis heart.csv, ou le génère si absent.

    Returns
    -------
    pd.DataFrame  (303 lignes × 14 colonnes)
    """
    if DATA_PATH.exists() and not force_regen:
        df = pd.read_csv(DATA_PATH)
        print(f"  [DATA] ✓ Dataset chargé ({len(df)} patients, {df.shape[1]} colonnes)")
    else:
        print("  [DATA] → Génération du dataset Heart Disease...")
        df = _generate_dataset()
        df.to_csv(DATA_PATH, index=False)
        print(f"  [DATA] ✓ Dataset sauvegardé : {DATA_PATH}")

    _print_summary(df)
    return df


def get_X_y(df: pd.DataFrame):
    """Sépare features et cible."""
    return df[FEATURE_NAMES].copy(), df[TARGET_NAME].copy()


# ── Résumé console ─────────────────────────────────────────
def _print_summary(df: pd.DataFrame):
    sain   = (df[TARGET_NAME] == 0).sum()
    malade = (df[TARGET_NAME] == 1).sum()
    print(f"\n  {'─'*48}")
    print(f"  DATASET — Heart Disease (Cleveland)")
    print(f"  {'─'*48}")
    print(f"  Patients total : {len(df)}")
    print(f"  Features       : {len(FEATURE_NAMES)}")
    print(f"  Sains   (0)    : {sain}  ({sain/len(df)*100:.1f}%)")
    print(f"  Malades (1)    : {malade} ({malade/len(df)*100:.1f}%)")
    print(f"  Valeurs NaN    : {df.isnull().sum().sum()}")
    print(f"  {'─'*48}\n")


# ── EDA — Analyse Exploratoire ─────────────────────────────
def eda_report(df: pd.DataFrame):
    """
    Génère 2 figures EDA :
      1. Distributions des features par classe
      2. Matrice de corrélation
    """
    _eda_distributions(df)
    _eda_correlation(df)


def _eda_distributions(df: pd.DataFrame):
    """Histogrammes des 6 features les plus importantes par classe."""
    top_feats = ["age", "thalach", "oldpeak", "chol", "trestbps", "ca"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.patch.set_facecolor(C["white"])
    fig.suptitle(
        "Distribution des features par classe — Heart Disease",
        fontsize=14, fontweight="bold", color=C["navy"], y=1.01,
    )

    for ax, feat in zip(axes.flat, top_feats):
        label = FEATURE_LABELS.get(feat, feat)
        for val, name, col in [(0, "Sain", C["teal"]), (1, "Malade", C["red"])]:
            subset = df[df[TARGET_NAME] == val][feat]
            ax.hist(subset, bins=20, alpha=0.6, label=name, color=col, edgecolor="none")
        ax.set_title(label, fontweight="bold", color=C["navy"], fontsize=11)
        ax.legend(fontsize=8)
        ax.set_facecolor(C["light"])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(colors=C["gray"])

    plt.tight_layout()
    path = EDA_DIR / "eda_distributions.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [EDA] ✓ Distributions sauvegardées : {path}")

def clean_data(df):
    df = df.copy()

    # supprimer doublons
    df = df.drop_duplicates()

    # vérifier valeurs manquantes
    df = df.fillna(df.mean(numeric_only=True))

    return df
def _eda_correlation(df: pd.DataFrame):
    """Heatmap de corrélation des features."""
    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor(C["white"])

    corr = df[FEATURE_NAMES + [TARGET_NAME]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    cmap = sns.diverging_palette(220, 10, s=80, l=55, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
        center=0, square=True, linewidths=0.5, ax=ax,
        annot_kws={"size": 8},
        xticklabels=[FEATURE_LABELS.get(f, f) for f in corr.columns],
        yticklabels=[FEATURE_LABELS.get(f, f) for f in corr.index],
    )
    ax.set_title("Matrice de Corrélation — Heart Disease Features",
                 fontsize=13, fontweight="bold", color=C["navy"], pad=14)
    plt.xticks(rotation=40, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)

    path = EDA_DIR / "eda_correlation.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [EDA] ✓ Corrélation sauvegardée : {path}")








    
