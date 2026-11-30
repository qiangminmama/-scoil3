import json
import sqlite3
import time
import uuid
from pathlib import Path

from industrial_cad.models import BracketParameters, FeatureOperation


class DesignSessions:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "industrial.sqlite"
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS design_versions (
                    session_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    parameters TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    assumptions TEXT NOT NULL,
                    created REAL NOT NULL,
                    PRIMARY KEY (session_id, version)
                )
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(design_versions)").fetchall()
            }
            if "operations" not in columns:
                conn.execute(
                    "ALTER TABLE design_versions ADD COLUMN operations TEXT NOT NULL DEFAULT '[]'"
                )

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def create(self, parameters: BracketParameters) -> dict:
        session_id = uuid.uuid4().hex
        self.save(
            session_id,
            1,
            parameters,
            "Create initial bracket",
            "Created initial parameterized bracket.",
            [],
            [],
        )
        return self.get(session_id)

    def save(
        self,
        session_id: str,
        version: int,
        parameters: BracketParameters,
        instruction: str,
        summary: str,
        assumptions: list[str],
        operations: list[FeatureOperation],
    ):
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO design_versions
                (session_id, version, parameters, instruction, summary, assumptions, created, operations)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    version,
                    parameters.model_dump_json(),
                    instruction,
                    summary,
                    json.dumps(assumptions, ensure_ascii=False),
                    time.time(),
                    json.dumps(
                        [operation.model_dump() for operation in operations],
                        ensure_ascii=False,
                    ),
                ),
            )

    def get(self, session_id: str, version: int | None = None) -> dict | None:
        query = "SELECT * FROM design_versions WHERE session_id=?"
        values: tuple = (session_id,)
        if version is None:
            query += " ORDER BY version DESC LIMIT 1"
        else:
            query += " AND version=?"
            values = (session_id, version)
        with self.connect() as conn:
            row = conn.execute(query, values).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["parameters"] = BracketParameters.model_validate_json(result["parameters"])
        result["assumptions"] = json.loads(result["assumptions"])
        result["operations"] = [
            FeatureOperation.model_validate(item)
            for item in json.loads(result["operations"])
        ]
        return result

    def history(self, session_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT version, instruction, summary, assumptions, operations, created
                FROM design_versions WHERE session_id=? ORDER BY version DESC
                """,
                (session_id,),
            ).fetchall()
        return [
            {
                **dict(row),
                "assumptions": json.loads(row["assumptions"]),
                "operations": json.loads(row["operations"]),
            }
            for row in rows
        ]
