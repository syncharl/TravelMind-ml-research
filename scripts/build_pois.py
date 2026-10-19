import argparse
from travelmind_ml.ingestion.config import load_config
from travelmind_ml.ingestion.pipeline import run_pipeline

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pois_moscow.yaml")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    print(run_pipeline(load_config(a.config), offline=a.offline))
