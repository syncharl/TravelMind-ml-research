import argparse
import json
from travelmind_ml.events import EventStore
from travelmind_ml.metrics import online_metrics

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="data/events/events.sqlite")
    a = p.parse_args()
    print(json.dumps(online_metrics(EventStore(a.db).events()), indent=2))
