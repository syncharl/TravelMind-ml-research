"""Write a separately attributed OSM crosswalk, using only exact Wikidata identifiers."""

import argparse
import csv
import gzip
from math import asin, cos, radians, sin, sqrt
from pathlib import Path


def distance(a, b):
    lat1, lon1, lat2, lon2 = map(
        radians, map(float, [a["latitude"], a["longitude"], b["latitude"], b["longitude"]])
    )
    return 12742000 * asin(
        min(1, sqrt(sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))
    )


def link(directory):
    with (directory / "places.csv").open(encoding="utf-8", newline="") as f:
        poi = {r["poi_id"]: r for r in csv.DictReader(f)}
    with (
        gzip.open(directory / "local_osm.csv.gz", "rt", encoding="utf-8", newline="") as f,
        (directory / "osm_links.csv").open("w", encoding="utf-8", newline="") as out,
    ):
        names = ["poi_id", "osm_id", "distance_m", "distance_check", "source_url"]
        writer = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        for row in csv.DictReader(f):
            q = row["wikidata_id"]
            if q in poi:
                gap = round(distance(poi[q], row))
                writer.writerow(
                    dict(
                        poi_id=q,
                        osm_id=row["source_id"],
                        distance_m=gap,
                        distance_check="within_300m" if gap <= 300 else "review",
                        source_url=row["source_url"],
                    )
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    link(p.parse_args().data)
