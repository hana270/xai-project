# ============================================================
#  model_trainer.py  —  Entraînement & Évaluation
#  Modèles : Random Forest + XGBoost
# ============================================================
"""
Entraîne deux modèles boîte-noire et génère un rapport
d'évaluation complet (métriques + graphiques).

Usage :
    from src.model_trainer import train_and_evaluate
    models, metrics = train_and_evaluate(X_tr, X_te, y_tr, y_te)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    confusion_matrix, roc_curve, classification_report,
)
from xgboost import XGBClassifier

from src.config import (
    RF_PARAMS, XGB_PARAMS, COMP_DIR,
    CLASS_NAMES, C, DPI, RANDOM_STATE,
)


def train_and_evaluate(X_tr, X_te, y_tr, y_te) -> tuple:
    """
    Entraîne RF + XGBoost et retourne modèles + métriques.

    Returns
    -------
    models  : dict {"rf": model, "xgb": model}
    metrics : dict {"rf": {...}, "xgb": {...}}
    """
    models  = _train(X_tr, y_tr)
    metrics = _evaluate(models, X_tr, X_te, y_tr, y_te)
    _plot_evaluation(metrics, X_te, y_te)
    return models, metrics


# ── Entraînement ───────────────────────────────────────────
def _train(X_tr, y_tr) -> dict:
    print("  [MODEL] → Entraînement Random Forest (300 arbres)...")
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_tr, y_tr)
    print("  [MODEL] ✓ Random Forest prêt")

    print("  [MODEL] → Entraînement XGBoost (300 estimateurs)...")
    xgb = XGBClassifier(**XGB_PARAMS, verbosity=0)
    xgb.fit(X_tr, y_tr)
    print("  [MODEL] ✓ XGBoost prêt")

    return {"rf": rf, "xgb": xgb}


# ── Évaluation ─────────────────────────────────────────────
def _evaluate(models, X_tr, X_te, y_tr, y_te) -> dict:
    labels = {"rf": "Random Forest", "xgb": "XGBoost"}
    metrics = {}

    print(f"\n  {'─'*62}")
    print(f"  {'Modèle':<22} {'Acc':>8} {'AUC':>8} {'F1':>8} {'CV-AUC':>12}")
    print(f"  {'─'*62}")

    for key, model in models.items():
        y_pred  = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1]

        cv_auc = cross_val_score(
            model, X_tr, y_tr,
            cv      = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring = "roc_auc",
        )

        metrics[key] = {
            "name"   : labels[key],
            "acc"    : accuracy_score(y_te, y_pred),
            "auc"    : roc_auc_score(y_te, y_proba),
            "f1"     : f1_score(y_te, y_pred),
            "cv_auc" : cv_auc.mean(),
            "cv_std" : cv_auc.std(),
            "cm"     : confusion_matrix(y_te, y_pred),
            "fpr"    : roc_curve(y_te, y_proba)[0],
            "tpr"    : roc_curve(y_te, y_proba)[1],
            "report" : classification_report(y_te, y_pred, target_names=CLASS_NAMES),
        }
        m = metrics[key]
        print(f"  {m['name']:<22} {m['acc']:>8.4f} {m['auc']:>8.4f} "
              f"{m['f1']:>8.4f} {m['cv_auc']:>8.4f}±{m['cv_std']:.3f}")

    print(f"  {'─'*62}\n")
    return metrics


# ── Figure d'évaluation ─────────────────────────────────────
def _plot_evaluation(metrics: dict, X_te, y_te):
    """
    Figure 2×3 :
      Col 1 : Matrice de confusion
      Col 2 : Courbe ROC
      Col 3 : Rapport de classification (texte)
    """
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C["white"])
    fig.suptitle(
        "Évaluation Complète des Modèles — Heart Disease",
        fontsize=15, fontweight="bold", color=C["navy"], y=1.01,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    cmap_cm  = sns.light_palette(C["teal"], as_cmap=True)

    for row, (key, m) in enumerate(metrics.items()):

        # ── Matrice de confusion ──
        ax_cm = fig.add_subplot(gs[row, 0])
        ax_cm.set_facecolor(C["light"])
        sns.heatmap(
            m["cm"], annot=True, fmt="d", cmap=cmap_cm,
            xticklabels=["Prédit Sain", "Prédit Malade"],
            yticklabels=["Réel Sain", "Réel Malade"],
            ax=ax_cm, cbar=False, linewidths=0.8,
            annot_kws={"size": 13, "fontweight": "bold"},
        )
        ax_cm.set_title(f"{m['name']}\nMatrice de Confusion",
                        fontweight="bold", color=C["navy"], fontsize=11)
        ax_cm.tick_params(colors=C["gray"], labelsize=9)

        # ── Courbe ROC ──
        ax_roc = fig.add_subplot(gs[row, 1])
        ax_roc.set_facecolor(C["light"])
        color  = C["teal"] if key == "rf" else C["mint"]
        ax_roc.plot(m["fpr"], m["tpr"], lw=2.5, color=color,
                    label=f"AUC = {m['auc']:.3f}")
        ax_roc.plot([0,1],[0,1], "--", lw=1, color=C["gray"])
        ax_roc.fill_between(m["fpr"], m["tpr"], alpha=0.10, color=color)
        ax_roc.set_title(f"{m['name']}\nCourbe ROC",
                         fontweight="bold", color=C["navy"], fontsize=11)
        ax_roc.set_xlabel("Taux Faux Positifs (FPR)", color=C["gray"])
        ax_roc.set_ylabel("Taux Vrais Positifs (TPR)", color=C["gray"])
        ax_roc.legend(fontsize=10, loc="lower right")
        for sp in ax_roc.spines.values(): sp.set_visible(False)

        # ── Métriques texte ──
        ax_txt = fig.add_subplot(gs[row, 2])
        ax_txt.set_facecolor(C["navy"])
        ax_txt.axis("off")
        text = (
            f"  {m['name']}\n"
            f"  {'─'*24}\n"
            f"  Accuracy  :  {m['acc']:.4f}\n"
            f"  ROC-AUC   :  {m['auc']:.4f}\n"
            f"  F1-Score  :  {m['f1']:.4f}\n"
            f"  CV-AUC    :  {m['cv_auc']:.4f} ± {m['cv_std']:.3f}\n"
        )
        ax_txt.text(0.05, 0.95, text, transform=ax_txt.transAxes,
                    fontsize=11, color=C["white"], va="top",
                    fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor=C["navy"],
                              edgecolor=C["teal"], lw=1.5))

    path = COMP_DIR / "model_evaluation.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [MODEL] ✓ Figure évaluation sauvegardée : {path}")
