"""Build the separate ODbL catalog of named, visitor-facing places in central Moscow."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from collections import Counter

import osmium

TAGS = {
    "tourism": {
        "museum": "museum",
        "gallery": "art",
        "viewpoint": "viewpoint",
        "theme_park": "attractions",
        "zoo": "animals",
        "aquarium": "animals",
    },
    "amenity": {
        "arts_centre": "culture",
        "marketplace": "market",
        "food_court": "market",
        "theatre": "stage",
        "cinema": "cinema",
        "library": "books",
        "planetarium": "science",
        "public_bath": "baths",
        "restaurant": "food",
        "cafe": "cafe",
        "ice_cream": "dessert",
        "music_venue": "music",
    },
    "leisure": {
        "park": "park",
        "garden": "garden",
        "ice_rink": "ice",
        "sports_centre": "sport",
        "water_park": "attractions",
        "swimming_pool": "swimming",
        "bowling_alley": "sport",
        "nature_reserve": "nature",
    },
    "shop": {
        "books": "books",
        "musical_instrument": "music_shop",
        "art": "art_shop",
        "craft": "craft",
        "antiques": "antiques",
    },
    "craft": {"pottery": "craft", "glassblower": "craft"},
}
BOUNDS = (55.65, 37.44, 55.83, 37.76)


def collect(pbf, out):
    kept = {}
    for o in osmium.FileProcessor(str(pbf)).with_locations().with_filter(osmium.filter.KeyFilter(*TAGS)):
        if not (o.is_node() or o.is_way()):
            continue
        t = o.tags
        name = (t.get("name:ru") or t.get("name") or "").strip()
        if (
            not name
            or t.get("access") in {"private", "no"}
            or any(t.get(key) == "yes" for key in ("abandoned", "disused", "demolished", "construction"))
        ):
            continue
        category = next((v[t[k]] for k, v in TAGS.items() if t.get(k) in v), "")
        if not category or re.search(r"кладбищ|надгроб|могил[аыяе]\b|захоронени|некропол", name, re.I):
            continue
        website = t.get("website") or t.get("contact:website", "")
        hours = t.get("opening_hours", "")
        address = " ".join(x for x in (t.get("addr:street"), t.get("addr:housenumber")) if x)
        desc = t.get("description:ru") or t.get("description", "")
        if not (website or t.get("wikidata") or len(desc) >= 35 or (hours and address)):
            continue
        if o.is_node():
            if not o.location.valid():
                continue
            lat, lon = o.location.lat, o.location.lon
            coordinate_method = "osm_node"
        else:
            coords = [(n.lat, n.lon) for n in o.nodes if n.location.valid()]
            if not coords:
                continue
            lat = (min(c[0] for c in coords) + max(c[0] for c in coords)) / 2
            lon = (min(c[1] for c in coords) + max(c[1] for c in coords)) / 2
            coordinate_method = "way_bbox_midpoint"
        if not (BOUNDS[0] <= lat <= BOUNDS[2] and BOUNDS[1] <= lon <= BOUNDS[3]):
            continue
        kind = "node" if o.is_node() else "way"
        row = {
            "source_id": f"{kind}/{o.id}",
            "name": name,
            "category": category,
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "coordinate_method": coordinate_method,
            "address": address,
            "website": website,
            "hours_as_mapped": hours,
            "wheelchair_as_mapped": t.get("wheelchair", ""),
            "fee_as_mapped": t.get("fee", ""),
            "cuisine": t.get("cuisine", ""),
            "sport": t.get("sport", ""),
            "description": desc,
            "wikidata_id": t.get("wikidata", ""),
            "osm_version": o.version,
            "source_url": f"https://www.openstreetmap.org/{kind}/{o.id}/history",
        }
        norm = " ".join(re.findall(r"[\w]+", name.casefold().replace("ё", "е")))
        key = (category, norm)
        merit = (
            sum(
                bool(row[k])
                for k in (
                    "description",
                    "address",
                    "website",
                    "hours_as_mapped",
                    "wheelchair_as_mapped",
                    "wikidata_id",
                    "cuisine",
                    "sport",
                )
            ),
            str(row["source_id"]),
        )
        if key not in kept or merit > kept[key][0]:
            kept[key] = (merit, row)
    rows = sorted((r for _, r in kept.values()), key=lambda r: (r["category"], r["name"], r["source_id"]))
    out.mkdir(parents=True, exist_ok=True)
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (out / "local_osm.csv.gz").write_bytes(gzip.compress(file.getvalue().encode(), mtime=0))
    with pbf.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    stats = {
        "source": "https://download.bbbike.org/osm/bbbike/Moscow/Moscow.osm.pbf",
        "source_sha256": digest,
        "attribution": "© OpenStreetMap contributors, ODbL 1.0; BBBike extract",
        "bounds_south_west_north_east": BOUNDS,
        "rows": len(rows),
        "categories": dict(Counter(r["category"] for r in rows)),
        "field_coverage": {k: sum(bool(r[k]) for r in rows) for k in rows[0]},
    }
    (out / "local_osm_audit.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pbf", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    collect(a.pbf, a.output)
