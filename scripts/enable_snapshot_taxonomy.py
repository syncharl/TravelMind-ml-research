"""One-time, checked compatibility patch for benchmark CLI --taxonomy.

Makes snapshot-specific taxonomy reproducible in run_benchmark.py,
freeze fingerprints, and tune_weights.py. Safely backs up the original.
Run once from the repository root.
"""

from pathlib import Path
import shutil

path = Path("src/travelmind_ml/benchmark.py")
source = path.read_text(encoding="utf-8")
replacements = [
    (
        "        args.config,\n    )\n    return pois, matrix, meta, profiles, split, labels, ranker",
        "        args.config,\n        args.taxonomy,\n    )\n    return pois, matrix, meta, profiles, split, labels, ranker",
    ),
    (
        '        p.add_argument("--" + flag, default=default)\n\n\ndef input_fingerprint',
        '        p.add_argument("--" + flag, default=default)\n    p.add_argument("--taxonomy", default="configs/taxonomy.yaml")\n\n\ndef input_fingerprint',
    ),
    (
        '        "configs/taxonomy.yaml",\n    ]\n    if Path(args.adjudication).exists():',
        "        args.taxonomy,\n    ]\n    if Path(args.adjudication).exists():",
    ),
]
updated = source
for old, new in replacements:
    if new in updated:
        continue
    if updated.count(old) != 1:
        raise SystemExit(
            "Cannot patch safely: source code differs from expected version; no file was changed"
        )
    updated = updated.replace(old, new, 1)
if updated == source:
    print("Already patched: --taxonomy supported")
else:
    backup = path.with_suffix(".py.before_snapshot_taxonomy.bak")
    if backup.exists():
        raise SystemExit(f"Backup already exists: {backup}; no changes made")
    shutil.copy2(path, backup)
    path.write_text(updated, encoding="utf-8")
    print(f"Patched {path}; backup: {backup}")

ignore = Path(".gitignore")
if ignore.exists():
    lines = ignore.read_text(encoding="utf-8").splitlines()
    added = []
    for entry in ("data/benchmarks/", "*.before_snapshot_taxonomy.bak"):
        if entry not in lines:
            added.append(entry)
    if added:
        with ignore.open("a", encoding="utf-8") as out:
            out.write("\n# Dataset Update snapshots and patch backups\n" + "\n".join(added) + "\n")
        print("Updated .gitignore:", ", ".join(added))
