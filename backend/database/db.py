"""Small SQLite persistence layer for completed experiments."""

import json
import sqlite3
from pathlib import Path
from datetime import datetime

DATABASE_PATH = Path(__file__).resolve().parents[1] / "experiments.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                model TEXT NOT NULL,
                optimizer TEXT NOT NULL,
                final_loss REAL NOT NULL,
                test_score TEXT NOT NULL,
                training_time REAL NOT NULL,
                result_json TEXT NOT NULL
            )
        """)


def save_experiment(result, dataset_name):
    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO experiments
            (created_at, dataset_name, model, optimizer, final_loss,
             test_score, training_time, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            dataset_name,
            result["model_label"],
            result["optimizer_label"],
            result["final_train_loss"],
            result["metrics"]["test_score_label"],
            result["training_time_seconds"],
            json.dumps(result)
        ))
        return cursor.lastrowid


def list_experiments():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, created_at, dataset_name, model, optimizer,
                   final_loss, test_score, training_time
            FROM experiments ORDER BY id DESC LIMIT 100
        """).fetchall()
    return [dict(row) for row in rows]
