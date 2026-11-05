import json
from pathlib import Path

if __name__ == "__main__":
    from travelmind_ml.data import load_pois
    from travelmind_ml.artifacts import sha256

    pois = load_pois("data/final/pois.csv")
    manifest = json.loads(Path("data/final/manifest.json").read_text(encoding="utf-8"))
    assert sha256("data/final/pois.csv") == manifest["sha256"]
    assert json.loads(Path("reports/quality_report.json").read_text(encoding="utf-8"))["passed"]
    print(f"PASS: {len(pois)} POI")
