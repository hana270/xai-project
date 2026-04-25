from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "heart.csv"
DB_PATH = BASE_DIR / "database" / "database.db"

RANDOM_STATE = 42
TEST_SIZE = 0.2