import csv
import json
from .schemas import POI, TripProfile


def load_pois(path):
    output = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values = {k: v for k, v in row.items() if k in POI.model_fields}
            for k, v in list(values.items()):
                if v == "":
                    values[k] = "" if k == "description" else None
            values["tags"] = json.loads(row.get("tags") or "[]")
            output.append(POI.model_validate(values))
    if not output or len({p.poi_id for p in output}) != len(output):
        raise ValueError("Empty catalog or duplicate poi_id")
    return output


def load_profiles(path):
    profiles = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row.pop("query_id")
            if key in profiles:
                raise ValueError("Duplicate query_id")
            for col in ["interests", "avoid_tags"]:
                row[col] = json.loads(row[col])
            row["pace"] = row.get("pace") or None
            profiles[key] = TripProfile.model_validate(row)
    return profiles
