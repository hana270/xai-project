# ============================================================
#  lime_explainer.py  —  Analyse LIME Complète
#  LimeTabularExplainer sur Random Forest
# ============================================================
"""
Génère 3 types de visualisations LIME :
  1. Explication individuelle (barchart + pie)
  2. Résumé global (contributions moyennes)
  3. Heatmap patients × features

Usage :
    from src.lime_explainer import run_lime
    lime_data = run_lime(model, X_tr, X_te, y_te, db)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from lime import lime_tabular

from src.config import (
    LIME_DIR, FEATURE_LABELS, CLASS_NAMES,
    LIME_INSTANCES, LIME_N_FEATURES, LIME_N_SAMPLES, C, DPI,
)


def run_lime(model, X_tr, X_te, y_te, db=None) -> dict:
    """
    Lance l'analyse LIME sur Random Forest.

    Returns
    -------
    dict {idx: {"explanation": ..., "features": [...], ...}}
    """
    print("\n  [LIME] → Initialisation LimeTabularExplainer...")

    explainer = lime_tabular.LimeTabularExplainer(
        training_data         = X_tr.values,
        feature_names         = list(X_tr.columns),
        class_names           = CLASS_NAMES,
        mode                  = "classification",
        discretize_continuous = True,
        random_state          = 42,
    )

    y_arr   = y_te.values if hasattr(y_te, "values") else np.array(y_te)
    results = {}

    for idx in LIME_INSTANCES:
        if idx >= len(X_te):
            continue

        instance   = X_te.iloc[idx].values
        true_lbl   = int(y_arr[idx])
        pred_lbl   = int(model.predict([instance])[0])
        proba      = model.predict_proba([instance])[0]

        print(f"  [LIME] → Patient #{idx+1}  "
              f"Réel={'Malade' if true_lbl else 'Sain'}  "
              f"Prédit={'Malade' if pred_lbl else 'Sain'}  "
              f"P(Malade)={proba[1]:.3f}")

        exp = explainer.explain_instance(
            data_row     = instance,
            predict_fn   = model.predict_proba,
            num_features = LIME_N_FEATURES,
            num_samples  = LIME_N_SAMPLES,
            labels       = (1,),
        )

        contribs = exp.as_list(label=1)

        results[idx] = {
            "exp"       : exp,
            "features"  : contribs,
            "true_lbl"  : true_lbl,
            "pred_lbl"  : pred_lbl,
            "proba"     : proba,
        }

        # Sauvegarde DB
        if db:
            db.save_lime_result(idx, true_lbl, pred_lbl,
                                float(proba[1]), contribs)

        _plot_individual(results[idx], idx)
        print(f"  [LIME] ✓ Patient #{idx+1} analysé")

    _plot_summary(results)
    _plot_heatmap(results, X_te)
    return results


# ══════════════════════════════════════════════════════════════
# 1 — Explication individuelle
# ══════════════════════════════════════════════════════════════
def _plot_individual(res: dict, idx: int):
    contribs = res["features"]
    names    = [c[0] for c in contribs]
    vals     = [c[1] for c in contribs]
    proba    = res["proba"]
    true_lbl = "Malade" if res["true_lbl"] else "Sain"
    pred_lbl = "Malade" if res["pred_lbl"] else "Sain"

    # Simplification des noms de conditions LIME
    short = []
    for n in names:
        found = False
        for k, v in FEATURE_LABELS.items():
            if k in n.lower():
                short.append(n.replace(k, v))
                found = True
                break
        if not found:
            short.append(n)

    colors  = [C["red"] if v > 0 else C["teal"] for v in vals]
    order   = np.argsort(np.abs(vals))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={"width_ratios": [3, 1]})
    fig.patch.set_facecolor(C["white"])
    fig.suptitle(
        f"LIME — Explication Patient #{idx+1}  |  "
        f"Réel : {true_lbl}  |  Prédit : {pred_lbl}",
        fontsize=13, fontweight="bold", color=C["navy"],
    )

    # ── Barchart ──
    ax1.set_facecolor(C["light"])
    sorted_names  = [short[i] for i in order]
    sorted_vals   = [vals[i] for i in order]
    sorted_colors = [colors[i] for i in order]

    bars = ax1.barh(sorted_names, sorted_vals,
                    color=sorted_colors, edgecolor="none", height=0.55)

    for bar, val in zip(bars, sorted_vals):
        ax1.text(
            val + (0.002 if val >= 0 else -0.002),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}", va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9.5, color=C["dark"],
        )
    ax1.axvline(0, color=C["navy"], lw=1.8)
    ax1.set_xlabel("Contribution LIME → P(Malade)", color=C["gray"])
    ax1.set_title("Importance locale des variables",
                  fontweight="bold", color=C["navy"])
    for sp in ax1.spines.values(): sp.set_visible(False)
    legend = [
        mpatches.Patch(color=C["red"],  label="↑ Augmente P(Malade)"),
        mpatches.Patch(color=C["teal"], label="↓ Réduit P(Malade)"),
    ]
    ax1.legend(handles=legend, fontsize=9)

    # ── Camembert ──
    ax2.set_facecolor(C["white"])
    ax2.axis("off")
    wedges, texts, autotexts = ax2.pie(
        proba,
        labels     = CLASS_NAMES,
        colors     = [C["teal"], C["red"]],
        autopct    = "%1.1f%%",
        startangle = 90,
        wedgeprops = {"edgecolor": "white", "linewidth": 2.5},
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight("bold")
        at.set_color("white")
    ax2.set_title("Probabilités\ndu modèle",
                  fontweight="bold", color=C["navy"])

    plt.tight_layout()
    path = LIME_DIR / f"1_lime_patient_{idx+1}.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [LIME] ✓ Explication individuelle : {path.name}")


# ══════════════════════════════════════════════════════════════
# 2 — Résumé global LIME
# ══════════════════════════════════════════════════════════════
def _plot_summary(results: dict):
    all_c = {}
    for res in results.values():
        for cond, val in res["features"]:
            key = None
            for fk, fd in FEATURE_LABELS.items():
                if fk in cond.lower():
                    key = fd
                    break
            key = key or cond.split(" ")[0]
            all_c.setdefault(key, []).append(abs(val))

    s = pd.Series({k: np.mean(v) for k, v in all_c.items()}).sort_values()

    q60 = s.quantile(0.60)
    bar_colors = [C["mint"] if v == s.max() else
                  C["teal"] if v >= q60 else
                  C["gray"] for v in s]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(C["white"])
    ax.set_facecolor(C["light"])

    bars = ax.barh(s.index, s.values, color=bar_colors,
                   edgecolor="none", height=0.6)
    for bar, val in zip(bars, s.values):
        ax.text(val + 0.0004, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left",
                fontsize=9, color=C["dark"])

    ax.set_title(
        "LIME — Importance Moyenne des Features\n"
        f"Calculée sur {len(results)} patients expliqués",
        fontsize=13, fontweight="bold", color=C["navy"], pad=12,
    )
    ax.set_xlabel("Contribution LIME absolue moyenne", color=C["gray"])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(colors=C["gray"])

    path = LIME_DIR / "2_lime_summary.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [LIME] ✓ Résumé global : {path.name}")


# ══════════════════════════════════════════════════════════════
# 3 — Heatmap patients × features
# ══════════════════════════════════════════════════════════════
def _plot_heatmap(results: dict, X_te):
    rows, idx_labels = [], []

    for idx, res in results.items():
        row = {}
        for cond, val in res["features"]:
            key = None
            for fk, fd in FEATURE_LABELS.items():
                if fk in cond.lower():
                    key = fd
                    break
            key = key or cond.split(" ")[0]
            row[key] = val
        rows.append(row)
        pred = "Malade" if res["pred_lbl"] else "Sain"
        idx_labels.append(f"Patient #{idx+1}\n({pred}  P={res['proba'][1]:.2f})")

    hdf = pd.DataFrame(rows, index=idx_labels).fillna(0)

    fig, ax = plt.subplots(figsize=(13, max(4, len(hdf) * 2)))
    fig.patch.set_facecolor(C["white"])

    cmap = sns.diverging_palette(10, 170, s=80, l=55, as_cmap=True)
    sns.heatmap(
        hdf, annot=True, fmt=".3f", cmap=cmap,
        center=0, linewidths=0.6, ax=ax,
        annot_kws={"size": 10, "fontweight": "bold"},
    )
    ax.set_title(
        "LIME Heatmap — Contributions par Patient × Feature\n"
        "Rouge = augmente P(Malade)  |  Bleu = diminue P(Malade)",
        fontsize=13, fontweight="bold", color=C["navy"], pad=14,
    )
    ax.set_xlabel("Feature", color=C["gray"])
    ax.set_ylabel("Patient", color=C["gray"])
    plt.xticks(rotation=38, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=10)

    path = LIME_DIR / "3_lime_heatmap.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C["white"])
    plt.close()
    print(f"  [LIME] ✓ Heatmap : {path.name}")


plt.show()