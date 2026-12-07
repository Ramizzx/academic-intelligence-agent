"""Shared local runtime paths and demo policy defaults."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

ARTIFACTS = Path(os.environ.get("AIA_ARTIFACTS_DIR") or ROOT / "artifacts").resolve()
DATABASE = ARTIFACTS / "academic.duckdb"
KNOWLEDGE = ROOT / "knowledge_base"
AGENT_LOG = Path(os.environ.get("AIA_AGENT_LOG_PATH") or ARTIFACTS / "agent_runs.jsonl")
REPORTS = ARTIFACTS / "reports"
READY = ARTIFACTS / "ready.json"

DEFAULT_MEDIUM = 0.30
DEFAULT_HIGH = 0.50
DEFAULT_CAPACITY = 60
