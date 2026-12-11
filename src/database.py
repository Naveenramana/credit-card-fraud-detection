
import sqlite3
from pathlib import Path
from datetime import datetime

# Database location
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "database" / "fraud_alerts.db"


def create_database():
    """Create the database and predictions table."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER,
                amount REAL NOT NULL,
                prediction INTEGER NOT NULL,
                fraud_probability REAL NOT NULL,
                actual_class INTEGER,
                created_at TEXT NOT NULL
            )
        """)

    print("Database initialized successfully!")


def save_prediction(transaction_id, amount, prediction,
                    fraud_probability, actual_class=None):
    """Save a model prediction."""

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO predictions (
                transaction_id,
                amount,
                prediction,
                fraud_probability,
                actual_class,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            transaction_id,
            amount,
            prediction,
            fraud_probability,
            actual_class,
            datetime.now().isoformat(timespec="seconds")
        ))


def get_recent_predictions(limit=20):
    """Retrieve the latest predictions."""

    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT * FROM predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    create_database()
