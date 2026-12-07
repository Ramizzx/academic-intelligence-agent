"""Run as `python -m src.reporting.scheduler` or from a system scheduler."""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src import config
from src.reporting.briefing import AUDIENCES, KINDS, generate_briefing


def run_job(output_dir: Path, audiences: list[str], kinds: list[str]) -> Path:
    timestamp = datetime.now(timezone.utc)
    output_dir.mkdir(parents=True, exist_ok=True)
    job_dir = output_dir / timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    record = {"started_at": timestamp.isoformat(), "status": "failed", "files": 0}
    try:
        job_dir.mkdir()
        for audience in audiences:
            for kind in kinds:
                brief = generate_briefing(config.DATABASE, config.ARTIFACTS, audience, kind)
                name = f"{kind}-{audience}".lower().replace(" ", "-")
                for key, extension in (("markdown", "md"), ("html", "html"), ("csv", "csv")):
                    (job_dir / f"{name}.{extension}").write_text(brief[key], encoding="utf-8")
                    record["files"] += 1
        record["status"] = "success"
    except Exception as error:
        record["error_type"] = type(error).__name__
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        with (output_dir / "job_runs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
    return job_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audience", choices=AUDIENCES, action="append")
    parser.add_argument("--kind", choices=KINDS, action="append")
    parser.add_argument("--output", type=Path, default=config.REPORTS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        directory = run_job(args.output, args.audience or list(AUDIENCES), args.kind or list(KINDS))
    except Exception:
        logging.exception("Briefing job failed")
        raise SystemExit(1)
    logging.info("Briefings written to %s", directory)
