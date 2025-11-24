import sqlite3
import os
from datetime import datetime

DB_DIR = "database"
DB_PATH = os.path.join(DB_DIR, "securenet.db")

def init_db():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            confidence REAL,
            image_path TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_detection(label: str, confidence: float, image_path: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO detections (label, confidence, image_path, timestamp) VALUES (?, ?, ?, ?)",
        (label, confidence, image_path, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
