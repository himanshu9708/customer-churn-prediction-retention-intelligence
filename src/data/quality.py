"""Store a quality report for each distinct raw CSV version."""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from src.config.settings import PROJECT_ROOT, RAW_DATA_PATH
from src.data.ingestion import load_raw_data
from src.data.validation import inspect_data


def check_dataset(path=RAW_DATA_PATH, output=PROJECT_ROOT / "reports" / "quality"):
    with path.open("rb") as source:
        version = hashlib.file_digest(source, "sha256").hexdigest()
    try:
        report = inspect_data(load_raw_data(path))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        report = {"status": "failed", "errors": [type(error).__name__]}

    if not report["errors"] and len(report["churn_values"]) < 2:
        report["errors"].append("Training requires both churn classes")
        report["status"] = "failed"

    report["sha256"] = version
    report["checked_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["source"] = path.name
    output.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(report, indent=2) + "\n"
    (output / f"{version}.json").write_text(contents, encoding="utf-8")
    (output / "latest.json").write_text(contents, encoding="utf-8")
    print(f"Quality report: {output / 'latest.json'}")
    print(f"Dataset SHA-256: {version}")
    if report["errors"]:
        raise ValueError("; ".join(report["errors"]))
    return report
