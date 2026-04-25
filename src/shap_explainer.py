# ============================================================
#  shap_explainer.py  —  Analyse SHAP Complète
#  TreeSHAP pour Random Forest + XGBoost
# ============================================================
"""
Génère 5 types de visualisations SHAP :
  1. Summary Plot  (dot)
  2. Bar Importance (globale)
  3. Waterfall individuel (N patients)
  4. Dependence Plots (top 4 features)
  5. Comparaison RF vs XGBoost

Usage :
    from src.shap_explainer import run_shap
    shap_data = run_shap(models, X_tr, X_te, y_te, db)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap

from src.config import (
    SHAP_DIR, FEATURE_LABELS,
    SHAP_INSTANCES, C, DPI,
)



def run_shap(models: dict, X_tr, X_te, y_te, db=None) -> dict:
    """
    Lance l'analyse SHAP complète sur RF et XGBoost.

    Parameters
    ----------
    models : {"rf": model, "xgb": model}
    db     : instance Database (optionnel, pour sauvegarde)

    Returns
    -------
    dict {"rf": {...}, "xgb": {...}}
    """
    results = {}
    labels  = {"rf": "Random Forest", "xgb": "XGBoost"}

    for key, model in models.items():
        name = labels[key]
        print(f"\n  [SHAP] → TreeExplainer — {name}...")

        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_te)

        # RF retourne une liste [classe0, classe1] → on garde classe 1
        sv = shap_values[:,:,1] if (hasattr(shap_values, "ndim") and shap_values.ndim == 3) else (shap_values[1] if isinstance(shap_values, list) else shap_values)
        ev = (explainer.expected_value[1]
              if isinstance(explainer.expected_value, (list, np.ndarray))
              else explainer.expected_value)

        mean_abs = {f: float(v) for f, v in zip(X_te.columns, np.abs(sv).mean(axis=0))}

        results[key] = {
            "name"      : name,
            "explainer" : explainer,
            "sv"        : sv,
            "expected"  : ev,
            "mean_abs"  : mean_abs,
        }

        print(f"  [SHAP] ✓ Valeurs calculées ({sv.shape})")

        # Sauvegarde DB
        if db:
            db.save_shap_scores(name, mean_abs)

        # Graphiques
        _plot_summary(sv, X_te, name, key)
        _plot_bar_importance(mean_abs, name, key)
        _plot_waterfall(sv, ev, X_te, y_te, name, key)
        _plot_dependence(sv, X_te, name, key)

    # Graphique comparatif
    _plot_comparison(results, X_te)
    return results


# ══════════════════════════════════════════════════════════════
# 1 — Summary Plot
# ══════════════════════════════════════════════════════════════
def _plot_summary(sv, X_te, name, key):
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor(C["white"])
    ax.set_facecolor(C["light"])

    shap.summary_plot(sv, X_te, show=False, plot_size=None)

    ax = plt.gca()
    ax.set_facecolor(C["light"])
    ax.set_title(
        f"SHAP Summary Plot — {name}\n"
        "Chaque point = 1 patient  |  Couleur = valeur feature (rouge=haute)",
        fontsize=12, fontweight="bold", color=C["navy"], pad=10,
    )
    ax.set_xlabel("Valeur SHAP  (impact sur P(Malade))", color=C["gray"])

    # Renommer les axes Y
    ytl = [FEATURE_LABELS.get(t.get_text(), t.get_text())
           for t in ax.get_yticklabels()]
    ax.set_yticklabels(ytl, fontsize=9.5)
    for sp in ax.spines.values(): sp.set_visible(False)

    path = SHAP_DIR / f"1_shap_summary_{key}.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [SHAP] ✓ Summary Plot : {path.name}")


# ══════════════════════════════════════════════════════════════
# 2 — Bar Importance Globale
# ══════════════════════════════════════════════════════════════
def _plot_bar_importance(mean_abs: dict, name, key):
    import pandas as pd
    s = pd.Series(mean_abs).sort_values()
    labels_fr = [FEATURE_LABELS.get(f, f) for f in s.index]

    # Couleurs graduées
    q75 = s.quantile(0.75)
    colors = [C["mint"] if v == s.max() else
              C["teal"] if v >= q75 else
              C["gray"] for v in s]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(C["white"])
    ax.set_facecolor(C["light"])

    bars = ax.barh(labels_fr, s.values, color=colors,
                   edgecolor="none", height=0.65)

    for bar, val in zip(bars, s.values):
        ax.text(val + 0.0008, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left",
                fontsize=9, color=C["dark"])

    ax.set_title(
        f"SHAP — Importance Globale des Features\n{name}",
        fontsize=13, fontweight="bold", color=C["navy"], pad=12,
    )
    ax.set_xlabel("Valeur SHAP moyenne  |φᵢ|  (contribution absolue)",
                  color=C["gray"])

    legend = [
        mpatches.Patch(color=C["mint"], label="⭐ Feature #1"),
        mpatches.Patch(color=C["teal"], label="Top 25 %"),
        mpatches.Patch(color=C["gray"], label="Autres"),
    ]
    ax.legend(handles=legend, fontsize=9, loc="lower right")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(colors=C["gray"])

    path = SHAP_DIR / f"2_shap_importance_{key}.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [SHAP] ✓ Bar Importance : {path.name}")


# ══════════════════════════════════════════════════════════════
# 3 — Waterfall individuel (N patients)
# ══════════════════════════════════════════════════════════════
def _plot_waterfall(sv, expected, X_te, y_te, name, key):
    n   = min(SHAP_INSTANCES, len(X_te))
    fig, axes = plt.subplots(n, 1, figsize=(13, 4 * n))
    fig.patch.set_facecolor(C["white"])
    fig.suptitle(
        f"SHAP Waterfall — {name}\n"
        "Explication individuelle de chaque prédiction",
        fontsize=13, fontweight="bold", color=C["navy"], y=1.01,
    )

    y_arr = y_te.values if hasattr(y_te, "values") else np.array(y_te)

    for i, ax in enumerate(axes if n > 1 else [axes]):
        ax.set_facecolor(C["light"])
        vals     = sv[i]
        feats    = list(X_te.columns)
        true_lbl = "Malade" if y_arr[i] == 1 else "Sain"

        # Top 8 par |SHAP|
        order  = np.argsort(np.abs(vals))[::-1][:8]
        f_lbls = [FEATURE_LABELS.get(feats[j], feats[j]) for j in order]
        f_vals = vals[order]
        f_data = X_te.iloc[i].values[order]

        colors = [C["red"] if v > 0 else C["teal"] for v in f_vals]

        bars = ax.barh(
            [f"{l}  (val={v:.2f})" for l, v in zip(f_lbls, f_data)],
            f_vals, color=colors, edgecolor="none", height=0.58,
        )
        for bar, val in zip(bars, f_vals):
            offset = 0.0012 if val >= 0 else -0.0012
            ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.4f}", va="center",
                    ha="left" if val >= 0 else "right",
                    fontsize=9, color=C["dark"])

        ax.axvline(0, color=C["navy"], lw=1.5)
        ax.set_title(
            f"Patient #{i+1}  |  Classe réelle : {true_lbl}  "
            f"|  Base SHAP : {expected:.3f}",
            fontsize=10, fontweight="bold", color=C["navy"],
        )
        ax.set_xlabel("Contribution SHAP → P(Malade)", color=C["gray"], fontsize=9)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(colors=C["gray"])

        # Légende rouge/teal
        legend = [
            mpatches.Patch(color=C["red"],  label="↑ Augmente risque"),
            mpatches.Patch(color=C["teal"], label="↓ Diminue risque"),
        ]
        ax.legend(handles=legend, fontsize=8.5, loc="lower right")

    plt.tight_layout()
    path = SHAP_DIR / f"3_shap_waterfall_{key}.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [SHAP] ✓ Waterfall ({n} patients) : {path.name}")


# ══════════════════════════════════════════════════════════════
# 4 — Dependence Plots (top 4 features)
# ══════════════════════════════════════════════════════════════
def _plot_dependence(sv, X_te, name, key):
    mean_abs = np.abs(sv).mean(axis=0)
    top4     = np.argsort(mean_abs)[::-1][:4]
    feats    = list(X_te.columns)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor(C["white"])
    fig.suptitle(
        f"SHAP Dependence Plots — Top 4 Features ({name})\n"
        "Relation entre la valeur de la feature et son impact SHAP",
        fontsize=13, fontweight="bold", color=C["navy"],
    )

    for ax, fi in zip(axes.flat, top4):
        feat  = feats[fi]
        label = FEATURE_LABELS.get(feat, feat)
        x_val = X_te[feat].values
        y_val = sv[:, fi]

        sc = ax.scatter(x_val, y_val, c=x_val, cmap="coolwarm",
                        alpha=0.7, s=28, edgecolors="none")
        ax.axhline(0, color=C["navy"], lw=1.2, linestyle="--", alpha=0.7)

        # Tendance
        z = np.polyfit(x_val, y_val, 1)
        p = np.poly1d(z)
        xs = np.linspace(x_val.min(), x_val.max(), 100)
        ax.plot(xs, p(xs), color=C["orange"], lw=2, linestyle="--",
                alpha=0.8, label="Tendance")

        ax.set_title(label, fontweight="bold", color=C["navy"], fontsize=11)
        ax.set_xlabel(feat, color=C["gray"])
        ax.set_ylabel("Valeur SHAP", color=C["gray"])
        ax.set_facecolor(C["light"])
        ax.legend(fontsize=8)
        plt.colorbar(sc, ax=ax, label="Valeur feature")
        for sp in ax.spines.values(): sp.set_visible(False)

    plt.tight_layout()
    path = SHAP_DIR / f"4_shap_dependence_{key}.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [SHAP] ✓ Dependence Plots : {path.name}")


# ══════════════════════════════════════════════════════════════
# 5 — Comparaison RF vs XGBoost
# ══════════════════════════════════════════════════════════════
def _plot_comparison(results: dict, X_te):
    import pandas as pd
    colors = [C["teal"], C["mint"]]
    feats  = list(X_te.columns)
    x      = np.arange(len(feats))
    w      = 0.38

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor(C["white"])
    ax.set_facecolor(C["light"])

    for i, (key, res) in enumerate(results.items()):
        vals = [res["mean_abs"].get(f, 0) for f in feats]
        bars = ax.bar(x + i * w, vals, w, label=res["name"],
                      color=colors[i], edgecolor="none", alpha=0.9)

    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(
        [FEATURE_LABELS.get(f, f) for f in feats],
        rotation=38, ha="right", fontsize=9, color=C["gray"],
    )
    ax.set_ylabel("Valeur SHAP moyenne |φᵢ|", color=C["gray"])
    ax.set_title(
        "Comparaison SHAP — Random Forest vs XGBoost\n"
        "Quelle méthode identifie les mêmes features importantes ?",
        fontsize=13, fontweight="bold", color=C["navy"], pad=12,
    )
    ax.legend(fontsize=11)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(colors=C["gray"])

    path = SHAP_DIR / "5_shap_rf_vs_xgb.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [SHAP] ✓ Comparaison RF vs XGB : {path.name}")


plt.show()