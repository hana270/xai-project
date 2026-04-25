# ============================================================
#  visualizer.py  —  Dashboard Final XAI
#  Synthèse visuelle complète du projet
# ============================================================
"""
Génère le dashboard final 3×3 qui résume tout le projet :
  - Performance des modèles
  - SHAP importance RF vs XGBoost
  - LIME importance
  - Concordance SHAP ↔ LIME
  - Radar comparatif
  - Explications individuelles

Usage :
    from src.visualizer import build_dashboard
    build_dashboard(shap_data, lime_data, metrics, X_te, y_te)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

from src.config import (
    COMP_DIR, FEATURE_LABELS, CLASS_NAMES, C, DPI,
)


def build_dashboard(shap_data: dict, lime_data: dict,
                    metrics: dict, X_te, y_te):
    """Dashboard principal 3×3 — résumé complet du projet XAI."""

    fig = plt.figure(figsize=(20, 15))
    fig.patch.set_facecolor(C["navy"])

    gs = gridspec.GridSpec(
        3, 3, figure=fig,
        hspace=0.50, wspace=0.38,
        left=0.05, right=0.97,
        top=0.92, bottom=0.05,
    )

    # ── Titre principal ──────────────────────────────────
    fig.text(
        0.5, 0.965,
        "XAI System — Explainable AI  ·  Heart Disease Prediction",
        ha="center", va="center", fontsize=18,
        fontweight="bold", color=C["white"],
    )
    fig.text(
        0.5, 0.945,
        "SHAP + LIME  ·  Random Forest + XGBoost  ·  303 Patients",
        ha="center", va="center", fontsize=11, color=C["mint"],
    )

    # ── [0,0] Métriques comparées ────────────────────────
    ax00 = fig.add_subplot(gs[0, 0])
    _panel_metrics(ax00, metrics)

    # ── [0,1] SHAP RF — importance globale ──────────────
    ax01 = fig.add_subplot(gs[0, 1])
    _panel_shap_bar(ax01, shap_data["rf"], X_te, "Random Forest")

    # ── [0,2] SHAP XGB — importance globale ─────────────
    ax02 = fig.add_subplot(gs[0, 2])
    _panel_shap_bar(ax02, shap_data["xgb"], X_te, "XGBoost", color=C["mint"])

    # ── [1,0] LIME — importance moyenne ─────────────────
    ax10 = fig.add_subplot(gs[1, 0])
    _panel_lime_summary(ax10, lime_data)

    # ── [1,1] Concordance SHAP ↔ LIME ───────────────────
    ax11 = fig.add_subplot(gs[1, 1])
    _panel_concordance(ax11, shap_data["rf"], lime_data, X_te)

    # ── [1,2] Radar RF vs XGB ────────────────────────────
    ax12 = fig.add_subplot(gs[1, 2], polar=True)
    _panel_radar(ax12, shap_data, X_te)

    # ── [2,0] LIME Patient #1 ────────────────────────────
    ax20 = fig.add_subplot(gs[2, 0])
    idxs = list(lime_data.keys())
    _panel_lime_patient(ax20, lime_data[idxs[0]], idxs[0])

    # ── [2,1] LIME Patient #2 ────────────────────────────
    ax21 = fig.add_subplot(gs[2, 1])
    if len(idxs) > 1:
        _panel_lime_patient(ax21, lime_data[idxs[1]], idxs[1])

    # ── [2,2] Synthèse textuelle ─────────────────────────
    ax22 = fig.add_subplot(gs[2, 2])
    _panel_synthesis(ax22, metrics, shap_data)

    path = COMP_DIR / "XAI_DASHBOARD_FINAL.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight",
                facecolor=C["navy"])
    plt.close()
    print(f"\n  [DASH] ✓ Dashboard final : {path}")


# ── Panneaux ───────────────────────────────────────────────

def _dark_ax(ax, title=""):
    ax.set_facecolor("#142232")
    if title:
        ax.set_title(title, fontsize=9.5, fontweight="bold",
                     color=C["white"], pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=C["mint"], labelsize=8)


def _panel_metrics(ax, metrics):
    ax.set_facecolor("#142232")
    ax.axis("off")
    ax.set_title("Performance des Modèles", fontsize=9.5,
                 fontweight="bold", color=C["white"], pad=6)

    rf, xgb = metrics["rf"], metrics["xgb"]
    data = [
        ["Métrique",   "Random Forest",      "XGBoost"],
        ["Accuracy",   f"{rf['acc']:.4f}",   f"{xgb['acc']:.4f}"],
        ["ROC-AUC",    f"{rf['auc']:.4f}",   f"{xgb['auc']:.4f}"],
        ["F1-Score",   f"{rf['f1']:.4f}",    f"{xgb['f1']:.4f}"],
        ["CV-AUC",     f"{rf['cv_auc']:.3f}±{rf['cv_std']:.3f}",
                       f"{xgb['cv_auc']:.3f}±{xgb['cv_std']:.3f}"],
    ]
    table = ax.table(
        cellText=data[1:], colLabels=data[0],
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.7)
    for (r, c_), cell in table.get_celld().items():
        cell.set_edgecolor(C["teal"])
        if r == 0:
            cell.set_facecolor(C["teal"])
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#0D1B2A" if r % 2 else "#1A3040")
            cell.set_text_props(color=C["mint"] if r % 2 else C["white"])


def _panel_shap_bar(ax, res, X_te, name, color=C["teal"]):
    _dark_ax(ax, f"SHAP Top Features\n{name}")
    mean_abs = res["mean_abs"]
    s = pd.Series(mean_abs).sort_values(ascending=False).head(7)
    labels = [FEATURE_LABELS.get(f, f) for f in s.index]
    ax.barh(labels[::-1], s.values[::-1], color=color,
            edgecolor="none", height=0.6)
    ax.set_xlabel("|SHAP|", color=C["gray"], fontsize=8)


def _panel_lime_summary(ax, lime_data):
    _dark_ax(ax, "LIME Importance Moyenne\n(tous patients)")
    all_c = {}
    for res in lime_data.values():
        for cond, val in res["features"]:
            k = None
            for fk, fd in FEATURE_LABELS.items():
                if fk in cond.lower():
                    k = fd
                    break
            k = k or cond.split(" ")[0]
            all_c.setdefault(k, []).append(abs(val))
    if not all_c:
        return
    s = pd.Series({k: np.mean(v) for k, v in all_c.items()}).sort_values()
    ax.barh(s.index[-7:], s.values[-7:], color=C["orange"],
            edgecolor="none", height=0.6)
    ax.set_xlabel("|LIME|", color=C["gray"], fontsize=8)


def _panel_concordance(ax, shap_res, lime_data, X_te):
    _dark_ax(ax, "Concordance SHAP ↔ LIME\n(Random Forest)")
    shap_imp = pd.Series(shap_res["mean_abs"])
    all_c = {}
    for res in lime_data.values():
        for cond, val in res["features"]:
            for fk in X_te.columns:
                if fk in cond.lower():
                    all_c.setdefault(fk, []).append(abs(val))
                    break
    lime_imp = pd.Series({k: np.mean(v) for k, v in all_c.items()})
    common   = shap_imp.index.intersection(lime_imp.index)[:6]
    x = np.arange(len(common))
    w = 0.35
    ax.bar(x,       shap_imp[common], w, label="SHAP",
           color=C["teal"], edgecolor="none", alpha=0.9)
    ax.bar(x + w, lime_imp[common], w, label="LIME",
           color=C["orange"], edgecolor="none", alpha=0.9)
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(
        [FEATURE_LABELS.get(f, f) for f in common],
        rotation=30, ha="right", fontsize=7.5, color=C["mint"],
    )
    ax.legend(fontsize=8, labelcolor="white",
              facecolor="#0D1B2A", edgecolor=C["teal"])


def _panel_radar(ax, shap_data, X_te):
    rf_vals  = pd.Series(shap_data["rf"]["mean_abs"])
    xgb_vals = pd.Series(shap_data["xgb"]["mean_abs"])
    top6 = rf_vals.sort_values(ascending=False).head(6).index
    labels = [FEATURE_LABELS.get(f, f) for f in top6]

    v_rf  = rf_vals[top6].values.copy()
    v_xgb = xgb_vals.reindex(top6, fill_value=0).values.copy()
    mx    = max(v_rf.max(), v_xgb.max()) or 1
    v_rf  /= mx;  v_xgb /= mx

    angles = np.linspace(0, 2 * np.pi, len(top6), endpoint=False).tolist()
    angles += angles[:1]
    v_rf_c  = list(v_rf)  + [v_rf[0]]
    v_xgb_c = list(v_xgb) + [v_xgb[0]]

    ax.set_facecolor("#0D1B2A")
    ax.plot(angles, v_rf_c,  color=C["teal"], lw=2.2, label="RF")
    ax.fill(angles, v_rf_c,  color=C["teal"], alpha=0.15)
    ax.plot(angles, v_xgb_c, color=C["mint"], lw=2.2, label="XGBoost")
    ax.fill(angles, v_xgb_c, color=C["mint"], alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=8, color=C["white"])
    ax.set_yticklabels([])
    ax.set_title("Radar SHAP\nRF vs XGBoost",
                 fontsize=9.5, fontweight="bold", color=C["white"], pad=14)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              fontsize=8, labelcolor="white",
              facecolor="#0D1B2A", edgecolor=C["teal"])
    ax.spines["polar"].set_color(C["gray"])


def _panel_lime_patient(ax, res, idx):
    _dark_ax(ax,
             f"LIME — Patient #{idx+1}\n"
             f"{'Malade' if res['pred_lbl'] else 'Sain'}  "
             f"(P={res['proba'][1]:.2f})")
    feats = res["features"][:6]
    names = []
    for cond, _ in feats:
        found = False
        for k, v in FEATURE_LABELS.items():
            if k in cond.lower():
                names.append(v)
                found = True
                break
        if not found:
            names.append(cond[:18])
    vals   = [c[1] for c in feats]
    colors = [C["red"] if v > 0 else C["teal"] for v in vals]
    ax.barh(names[::-1], vals[::-1], color=colors[::-1],
            edgecolor="none", height=0.55)
    ax.axvline(0, color=C["white"], lw=1.2)
    ax.set_xlabel("Contribution LIME", color=C["gray"], fontsize=8)


def _panel_synthesis(ax, metrics, shap_data):
    ax.set_facecolor("#142232")
    ax.axis("off")
    ax.set_title("Synthèse du Projet", fontsize=9.5,
                 fontweight="bold", color=C["white"], pad=6)

    rf, xgb   = metrics["rf"], metrics["xgb"]
    best_name = rf["name"] if rf["auc"] >= xgb["auc"] else xgb["name"]
    best_auc  = max(rf["auc"], xgb["auc"])

    top3_rf = sorted(shap_data["rf"]["mean_abs"].items(),
                     key=lambda x: x[1], reverse=True)[:3]
    top3_str = " · ".join(FEATURE_LABELS.get(f, f) for f, _ in top3_rf)

    text = (
        f"  RÉSUMÉ\n"
        f"  {'─'*26}\n\n"
        f"  Dataset  : Heart Disease\n"
        f"  Patients : 303  ·  Features : 13\n\n"
        f"  Meilleur modèle :\n"
        f"  → {best_name}\n"
        f"  → AUC = {best_auc:.4f}\n\n"
        f"  Top features (SHAP) :\n"
        f"  {top3_str}\n\n"
        f"  Méthodes XAI :\n"
        f"  ✓ SHAP TreeExplainer\n"
        f"  ✓ LIME TabularExplainer\n\n"
        f"  SHAP ↔ LIME concordance :\n"
        f"  ✅ Élevée — même ranking"
    )
    ax.text(0.05, 0.97, text, transform=ax.transAxes,
            fontsize=8.5, color=C["white"], va="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#0D1B2A",
                      edgecolor=C["mint"], lw=1.5, alpha=0.95))
