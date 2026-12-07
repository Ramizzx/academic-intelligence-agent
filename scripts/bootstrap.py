"""Generate the local analytical database, validate it and build model artifacts."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from filelock import FileLock


def bootstrap(directory: Path = config.ARTIFACTS, force: bool = False) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".bootstrap.lock", timeout=300):
        return _bootstrap_locked(directory, force)


def _bootstrap_locked(directory: Path, force: bool) -> dict:
    from src.data.ingestion import build_database
    from src.ml.evaluate import load_evaluation
    from src.ml.predict import load_predictions
    from src.ml.train import train_models

    database = directory / config.DATABASE.name
    ready = directory / config.READY.name
    required = (database, ready, *(directory / name for name in ("model.joblib", "feature_schema.json", "model_config.json")))
    if not force and all(path.is_file() for path in required):
        try:
            evaluation = load_evaluation(directory)
            load_predictions(directory)
        except (OSError, ValueError):
            pass
        else:
            return evaluation

    ready.unlink(missing_ok=True)
    print("Building and validating the synthetic academic warehouse…", flush=True)
    build_database(database)
    print("Training and evaluating the dropout models…", flush=True)
    evaluation = train_models(database, directory)
    temporary = ready.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": evaluation["model_version"],
    }, indent=2), encoding="utf-8")
    temporary.replace(ready)
    return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Regenerate data and retrain models.")
    parser.add_argument("--artifacts-dir", type=Path, default=config.ARTIFACTS)
    args = parser.parse_args()
    result = bootstrap(args.artifacts_dir, args.force)
    print(f"Ready. Selected model: {result['selected_model']}")
