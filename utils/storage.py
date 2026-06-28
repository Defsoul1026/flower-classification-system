"""SQLite 本地用户与识别历史存储。"""
from __future__ import annotations
import hashlib
import sqlite3
from utils.config import LOGS_DIR

DB_PATH = LOGS_DIR / "flower_app.db"

def _connection() -> sqlite3.Connection:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP, filename TEXT, prediction TEXT, confidence REAL)")
    return conn

def authenticate(username: str, password: str) -> bool:
    """首次使用的账号会注册；后续需校验密码，适用于本地演示。"""
    digest = hashlib.sha256(password.encode()).hexdigest()
    with _connection() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE username=?", (username,)).fetchone()
        if row is None:
            conn.execute("INSERT INTO users VALUES (?,?)", (username, digest)); return True
        return row[0] == digest

def save_history(filename: str, prediction: str, confidence: float) -> None:
    with _connection() as conn: conn.execute("INSERT INTO history(filename,prediction,confidence) VALUES(?,?,?)", (filename, prediction, confidence))

def recent_history(limit: int = 10) -> list[tuple]:
    with _connection() as conn: return conn.execute("SELECT created_at,filename,prediction,confidence FROM history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
