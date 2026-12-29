import os
import json
from contextlib import contextmanager
from typing import Optional, Dict, Any, Generator, List
import sqlite3
from datetime import datetime, timezone


def get_cst_time():
    return datetime.now(timezone.utc).isoformat()

class SessionDatabaseManager:
    def __init__(self, db_path: str = "sessions.db", system_prompt: Optional[str] = None) -> None:
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.db_path = db_path
        if not os.path.exists(os.path.dirname(db_path)):
            os.makedirs(os.path.dirname(db_path))
        self._init_db()

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    history JSON,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            yield conn
        finally:
            conn.close()

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()
            if row:
                return {
                    "session_id": row["session_id"],
                    "history": json.loads(row["history"]),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"]
                }
            return None

    def create_session(self, session_id: str, system_prompt: Optional[str]=None) -> Dict[str, Any]:
        initial_history = [
            {"role": "system", "content": system_prompt or self.system_prompt}
        ]
        current_time = get_cst_time()  # 使用 get_cst_time 获取当前时间
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, history, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, json.dumps(initial_history), current_time, current_time)
            )
            conn.commit()
        return self.get_session(session_id)

    def update_session(self, session_id: str, new_history: List[Dict[str, str]]) -> None:
        with self._get_connection() as conn:
            conn.execute(
                "UPDATE sessions SET history = ?, updated_at = ? WHERE session_id = ?",
                (json.dumps(new_history), get_cst_time(), session_id)
            )
            conn.commit()
