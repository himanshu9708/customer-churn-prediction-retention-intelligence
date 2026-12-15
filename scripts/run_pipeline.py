"""Run the reproducible customer-churn pipeline end to end.

This orchestrator intentionally runs existing phase modules instead of duplicating
their logic. Model training and evaluation require the local dataset/model
environment to be available.
"""
from pathlib import Path
import json
import logging
import time
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(module: str) -> None:
    print(f"\n=== Running {module} ===", flush=True)
    start = time.monotonic()
    logging.info("Started %s", module)
    try:
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
    except (OSError, subprocess.CalledProcessError):
        logging.exception("Failed %s after %.2fs", module, time.monotonic() - start)
        raise
    logging.info("Completed %s in %.2fs", module, time.monotonic() - start)


def main() -> None:
    run("src.data.run_ingestion")
    report = ROOT / "reports" / "quality" / "latest.json"
    if report.exists():
        quality = json.loads(report.read_text(encoding="utf-8"))
        logging.info("Dataset %s, eligible rows %s", quality["sha256"], quality["eligible_rows"])
    run("src.data.run_cleaning")
    run("src.features.build_features")
    run("src.models.train_models")
    run("src.evaluation.evaluate_models")
    run("src.retention.retention_engine")
    print("\n=== Pipeline completed successfully ===")


if __name__ == "__main__":
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=logs / "pipeline.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
