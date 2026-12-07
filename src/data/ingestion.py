"""Validate and publish an idempotent database artifact by atomic replacement."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from src.data.database import connect
from src.data.generate_data import AS_OF_DATE, SEED, generate_data
from src.data.validation import TABLES, reconcile, validate_tables


class DataQualityError(RuntimeError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__("Data quality gate failed: " + ", ".join(report["failed_rules"]))


def build_database(db_path: str | Path, *, inject_error: bool = False, seed: int = SEED) -> dict:
    """Publish a complete database only when all quality checks have passed."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    frames = generate_data(seed)
    if inject_error:
        _inject_error(frames)
    with TemporaryDirectory(prefix=".staging-", dir=db_path.parent) as staging:
        staged_db = Path(staging) / "warehouse.duckdb"
        with connect(staged_db, read_only=False) as conn:
            report = validate_tables(conn, frames)
            if report["failed_rules"]:
                raise DataQualityError(report)
            _create_layers(conn)
            reconcile(conn, report)
            if report["failed_rules"]:
                raise DataQualityError(report)
            report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            report["seed"] = seed
            conn.execute("CREATE TABLE main.pipeline_run (report JSON NOT NULL)")
            conn.execute("INSERT INTO main.pipeline_run VALUES (?)", [json.dumps(report)])
        staged_db.replace(db_path)
    return report


def _create_layers(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("CREATE SCHEMA raw; CREATE SCHEMA validated;")
    for name, table in TABLES.items():
        columns = ", ".join(f"{col} {dtype}" for col, dtype in table.columns.items())
        select_columns = ", ".join(table.columns)
        conn.execute(f"CREATE TABLE raw.{name} ({columns})")
        conn.execute(f"INSERT INTO raw.{name} SELECT {select_columns} FROM source_{name}")
        conn.execute(f"CREATE VIEW validated.{name} AS SELECT {select_columns} FROM raw.{name}")
    conn.execute("CREATE TABLE main.demo_clock (as_of_date DATE PRIMARY KEY)")
    conn.execute("INSERT INTO main.demo_clock VALUES (?)", [AS_OF_DATE])
    conn.execute(Path(__file__).with_name("views.sql").read_text(encoding="utf-8"))


def read_quality(db_path: str | Path) -> dict:
    with connect(db_path) as conn:
        return json.loads(conn.execute("SELECT report FROM main.pipeline_run").fetchone()[0])


def demonstrate_validation_error() -> dict:
    """Validate an isolated, altered input without touching the published database."""
    frames = generate_data()
    _inject_error(frames)
    with connect(":memory:", read_only=False) as conn:
        return validate_tables(conn, frames)


def _inject_error(frames: dict[str, pd.DataFrame]) -> None:
    attendance = frames["attendance_events"].copy()
    attendance.loc[0, "sessions_attended"] = 999
    frames["attendance_events"] = pd.concat([attendance, attendance.iloc[[1]]], ignore_index=True)
