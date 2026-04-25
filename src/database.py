import sqlite3
from src.config import DB_PATH

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model TEXT,
        accuracy REAL
    )
    """)

    conn.commit()
    conn.close()

def save_result(model_name, accuracy):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("INSERT INTO results (model, accuracy) VALUES (?, ?)",
                   (model_name, accuracy))

    conn.commit()
    conn.close()