"""Connection settings for the local analytical database."""

from pathlib import Path

import duckdb


def connect(db_path: str | Path, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=read_only, config={"threads": 2})
