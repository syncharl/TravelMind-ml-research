"""Run TravelMind benchmark on one isolated dataset version and its taxonomy."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="e.g. data/benchmarks/v1")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument(
        "--dev-report", help="Verified dev report JSON used to choose the model before freeze"
    )
    parser.add_argument("--freeze-file", help="Override default reports/<version>_freeze.json")
    parser.add_argument("--out", help="Override default reports/experiments/<version>")
    parser.add_argument("--config", help="Optional tuned ranker.yaml to use for this run")
    args = parser.parse_args()
    ds = Path(args.dataset)
    version = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))["version"]
    freeze = args.freeze_file or f"reports/{version}_freeze.json"
    out = args.out or f"reports/experiments/{version}"
    Path(freeze).parent.mkdir(parents=True, exist_ok=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/run_benchmark.py",
        "--pois",
        str(ds / "pois.csv"),
        "--embeddings",
        str(ds / "embeddings"),
        "--profiles",
        str(ds / "profiles.csv"),
        "--split-file",
        str(ds / "split.json"),
        "--judgements",
        str(ds / "judgements.csv"),
        "--adjudication",
        str(ds / "adjudication.csv"),
        "--config",
        args.config or str(ds / "ranker.yaml"),
        "--taxonomy",
        str(ds / "taxonomy.yaml"),
        "--split",
        args.split,
        "--freeze-file",
        freeze,
        "--out",
        out,
    ]
    if args.freeze:
        cmd.append("--freeze")
    if args.dev_report:
        cmd.extend(["--dev-report", args.dev_report])
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
