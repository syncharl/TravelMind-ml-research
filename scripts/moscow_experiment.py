"""Run the Moscow v3 experiment from the repository root."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

from travelmind_ml.moscow_v3 import evaluation, ranking, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("artifacts/moscow_v3"))
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "pilot", "freeze", "study-prepare", "study-summary", "unpack-local"):
        commands.add_parser(name)
    rank = commands.add_parser("rank")
    rank.add_argument("--model-path", type=Path)
    for name in ("packets", "adjudicate", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    work = args.work
    cfg = ranking.read_json(ranking.BASE / "protocol.json")
    if args.cmd == "audit":
        manifest = evaluation.validate()
        result = {
            "release": cfg["id"],
            "files_verified": len(manifest["sha256"]),
            "catalog": ranking.read_json(ranking.BASE / "data/catalog_audit.json"),
        }
    elif args.cmd == "rank":
        evaluation.validate()
        ranking.build_rankings(work / "rerun", args.model_path)
        supplied = ranking.read_json(ranking.BASE / "data/rankings.json")
        rerun = ranking.read_json(work / "rerun/rankings.json")
        differences = {m: sum(rerun[q][m] != supplied[q][m] for q in supplied) for m in cfg["variants"]}
        result = {"output": str(work / "rerun"), "lists_with_different_order": differences}
    elif args.cmd == "packets":
        result = evaluation.packets(work, args.split)
    elif args.cmd == "adjudicate":
        result = evaluation.resolved(work, args.split, prepare=True)
    elif args.cmd == "score":
        result = evaluation.evaluate(work, args.split)
    elif args.cmd == "freeze":
        result = evaluation.freeze(work)
    elif args.cmd == "pilot":
        result = evaluation.pilot_report()
        ranking.dump(work / "pilot_report.json", result)
        result = {k: v for k, v in result.items() if k != "by_profile"}
    elif args.cmd == "study-prepare":
        result = study.prepare(work)
    elif args.cmd == "study-summary":
        result = study.summarize(work)
    elif args.cmd == "unpack-local":
        evaluation.validate()
        work.mkdir(parents=True, exist_ok=True)
        target = work / "local_osm.csv"
        with gzip.open(ranking.BASE / "data/local_osm.csv.gz", "rb") as src, target.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        result = {"csv": str(target)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
