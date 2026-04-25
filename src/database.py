# ============================================================
#  database.py — VERSION CORRIGÉE PRO
# ============================================================

import sqlite3
import json
from datetime import datetime
from typing import Optional
from src.config import DB_PATH


class Database:
    def __init__(self):
        self.path = DB_PATH
        self._init_tables()

    # ─────────────────────────────────────────
    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    # ─────────────────────────────────────────
    def _init_tables(self):
        with self._connect() as conn:
            conn.executescript("""
                
                DROP TABLE IF EXISTS model_results;
                DROP TABLE IF EXISTS shap_scores;
                DROP TABLE IF EXISTS lime_scores;

                CREATE TABLE model_results (
                    model_name  TEXT PRIMARY KEY,
                    accuracy    REAL,
                    roc_auc     REAL,
                    f1_score    REAL,
                    n_train     INTEGER,
                    n_test      INTEGER,
                    run_date    TEXT
                );

                CREATE TABLE shap_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    feature TEXT,
                    mean_abs_shap REAL,
                    run_date TEXT
                );

                CREATE TABLE lime_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_idx INTEGER,
                    true_label INTEGER,
                    pred_label INTEGER,
                    proba_sick REAL,
                    contributions TEXT,
                    run_date TEXT
                );
            """)
        print("  [DB] ✓ Base réinitialisée proprement")

    # ─────────────────────────────────────────
    def save_model_result(self, model_name, accuracy, roc_auc, f1, n_train=0, n_test=0):
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO model_results
                (model_name, accuracy, roc_auc, f1_score, n_train, n_test, run_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                model_name,
                round(accuracy, 4),
                round(roc_auc, 4),
                round(f1, 4),
                n_train,
                n_test,
                datetime.now().isoformat()
            ))

        print(f"  [DB] ✓ {model_name} sauvegardé (clean)")

    # ─────────────────────────────────────────
    def save_shap_scores(self, model_name, feature_scores):
        with self._connect() as conn:
            for feat, val in feature_scores.items():
                conn.execute("""
                    INSERT OR REPLACE INTO shap_scores
                    (model_name, feature, mean_abs_shap, run_date)
                    VALUES (?, ?, ?, ?)
                """, (
                    model_name ,
                    feat,
                    float(val),
                    datetime.now().isoformat()
                ))

        print(f"  [DB] ✓ SHAP {model_name} sauvegardé")

    # ─────────────────────────────────────────
    def save_lime_result(self, patient_idx, true_label, pred_label, proba_sick, contributions):
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO lime_scores
                (patient_idx, true_label, pred_label, proba_sick, contributions, run_date)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                patient_idx,
                true_label,
                pred_label,
                round(proba_sick, 4),
                json.dumps(contributions),
                datetime.now().isoformat()
            ))

        print(f"  [DB] ✓ LIME patient {patient_idx}")

    # ─────────────────────────────────────────
    def get_all_results(self):
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM model_results").fetchall()
        return [dict(r) for r in rows]

    # ─────────────────────────────────────────
    def print_summary(self):
        results = self.get_all_results()

        print("\n" + "═" * 60)
        print("  📊  RÉSUMÉ BASE DE DONNÉES (CLEAN)")
        print("═" * 60)

        for r in results:
            print(f"{r['model_name']} → Acc={r['accuracy']} | AUC={r['roc_auc']} | F1={r['f1_score']}")

        print("═" * 60)