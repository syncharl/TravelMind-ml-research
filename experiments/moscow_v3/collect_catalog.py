"""Recollect a new, dated Moscow snapshot. The distributed CSVs run without network access."""

import argparse
import calendar
import csv
import gzip
import hashlib
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import mwparserfromhell

HERE = Path(__file__).resolve().parent
TAX = json.loads((HERE / "taxonomy.json").read_text(encoding="utf-8"))
API = "https://www.wikidata.org/w/api.php"
WP = "https://ru.wikipedia.org/w/api.php"
WV = "https://ru.wikivoyage.org/w/api.php"
AGENT = "TravelMindResearch/3.0 (https://github.com/syncharl/TravelMind-ml-research)"
BURIAL = re.compile(
    r"\b(могил[аыяе]|надгроби[ея]|захоронени[ея]|кладбищ[аеу]|некропол[ья]|склеп|усыпальница|мавзолей)\b",
    re.I,
)
DEFUNCT = re.compile(
    r"\b(утраченный|утраченная|несохранивш\w+|снес[её]нн\w+|уничтоженн\w+|упраздн[её]нн\w+|несуществующ\w+|ликвидированн\w+|бывш(?:ее|ий|ая) (?:кинотеатр|стадион|ресторан|кафе|театр|рынок))\b",
    re.I,
)
GUIDE_TYPES = {"see", "do", "eat", "drink", "buy"}
GUIDE_CATEGORY = {"eat": "food", "drink": "food", "buy": "market"}


def get(url, cache):
    dest = cache / (hashlib.sha256(url.encode()).hexdigest() + ".json.gz")
    if dest.exists():
        with gzip.open(dest, "rt", encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=90) as r:
                body = r.read()
            obj = json.loads(body)
            if "error" in obj:
                raise ValueError(obj["error"])
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(body, mtime=0))
            tmp.replace(dest)
            return obj
        except HTTPError as exc:
            if exc.code in (400, 404, 410) or attempt == 4:
                raise
            time.sleep(2**attempt)
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def api(endpoint, cache, **params):
    return get(endpoint + "?" + urlencode({"format": "json", **params}), cache)


def batches(seq, n):
    return [seq[i : i + n] for i in range(0, len(seq), n)]


def collect(cache):
    selected = defaultdict(set)
    with (HERE / "discovery.csv").open(encoding="utf-8") as seed:
        for row in csv.DictReader(seed):
            selected[row["category"]].add(row["poi_id"])
    titles = ["Москва"]
    args = {}
    while True:
        doc = api(WV, cache, action="query", list="allpages", apprefix="Москва/", aplimit=200, **args)
        titles.extend(x["title"] for x in doc["query"]["allpages"] if "Аэропорт" not in x["title"])
        if "continue" not in doc:
            break
        args = doc["continue"]

    def guide(title):
        doc = api(
            WV,
            cache,
            action="query",
            prop="revisions",
            rvprop="ids|timestamp|content",
            rvslots="main",
            titles=title,
            formatversion=2,
        )
        rev = doc["query"]["pages"][0]["revisions"][0]
        out = []
        for t in mwparserfromhell.parse(rev["slots"]["main"]["content"]).filter_templates():
            if not t.name.matches("listing"):
                continue
            fields = {str(k.name).strip().lower(): k.value.strip_code().strip() for k in t.params}
            if fields.get("type") not in GUIDE_TYPES or not fields.get("name"):
                continue
            out.append({**fields, "guide_title": title, "guide_rev": rev["revid"]})
        return out

    with ThreadPoolExecutor(3) as pool:
        listings = [r for result in pool.map(guide, titles) for r in result]
    ids = set.union(*selected.values()) | {
        r["wdid"].strip() for r in listings if re.fullmatch(r"Q\d+", r.get("wdid", ""))
    }
    editorial = {}
    manual = read_curated()
    for chunk in batches(list(manual), 25):
        result = api(
            WP,
            cache,
            action="query",
            prop="pageprops",
            ppprop="wikibase_item",
            titles="|".join(chunk),
            redirects=1,
            formatversion=2,
        )["query"]
        alias = {x["from"]: x["to"] for x in result.get("normalized", []) + result.get("redirects", [])}
        found = {p["title"]: p.get("pageprops", {}).get("wikibase_item") for p in result["pages"]}
        for title in chunk:
            resolved = title
            while resolved in alias and resolved != alias[resolved]:
                resolved = alias[resolved]
            if found.get(resolved):
                editorial[found[resolved]] = manual[title]
    ids.update(editorial)

    def entities(chunk):
        return api(
            API,
            cache,
            action="wbgetentities",
            ids="|".join(chunk),
            languages="ru|en",
            props="info|labels|descriptions|claims|sitelinks",
            sitefilter="ruwiki|enwiki",
        )["entities"]

    with ThreadPoolExecutor(3) as pool:
        items = {q: e for batch in pool.map(entities, batches(sorted(ids), 24)) for q, e in batch.items()}
    article_titles = sorted(
        {e["sitelinks"]["ruwiki"]["title"] for e in items.values() if "ruwiki" in e.get("sitelinks", {})}
    )

    def articles(chunk):
        params = dict(
            action="query",
            titles="|".join(chunk),
            formatversion=2,
            redirects=1,
            prop="info|extracts|pageviews|pageprops",
            exintro=1,
            explaintext=1,
            exchars=900,
            exlimit=16,
            ppprop="wikibase_item|disambiguation",
        )
        merged = {}
        while True:
            result = api(WP, cache, **params)
            for page in result["query"]["pages"]:
                merged.setdefault(page["title"], {}).update(page)
            if "continue" not in result:
                break
            params.update(result["continue"])
        return merged.values()

    with ThreadPoolExecutor(3) as pool:
        pages = {
            p["pageprops"]["wikibase_item"]: p
            for batch in pool.map(articles, batches(article_titles, 16))
            for p in batch
            if p.get("pageprops", {}).get("wikibase_item") and "disambiguation" not in p["pageprops"]
        }
    return selected, listings, items, pages, editorial


def read_curated():
    with (HERE / "curated_titles.csv").open(encoding="utf-8") as file:
        return {r["title"]: r["category"] for r in csv.DictReader(file)}


def values(e, key):
    statements = [
        s
        for s in e.get("claims", {}).get(key, [])
        if s.get("rank") != "deprecated" and "datavalue" in s["mainsnak"]
    ]
    preferred = [s for s in statements if s.get("rank") == "preferred"]
    return [s["mainsnak"]["datavalue"]["value"] for s in (preferred or statements)]


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text.replace("\u0301", "")).split())


def classify(name, kinds, guide_type):
    # The same public primary category is used by all ranking methods and the diversity metric.
    for key, spec in TAX.items():
        if re.search(spec["name"], name, re.I):
            return key
    for key, spec in TAX.items():
        if kinds.intersection(spec["classes"]):
            return key
    return GUIDE_CATEGORY.get(guide_type, "")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def urls(q):
    return "https://www.wikidata.org/wiki/" + q


def build(cache, output, month, cap):
    selected, listings, items, pages, editorial = collect(cache)
    indexed = defaultdict(list)
    for row in listings:
        indexed[row.get("wdid", "")].append(row)
    year, m = map(int, month.split("-"))
    days = [f"{month}-{d:02}" for d in range(1, calendar.monthrange(year, m)[1] + 1)]

    def monthly(q):
        title = pages[q]["title"]
        link = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/ru.wikipedia.org/all-access/user/"
            + quote(title.replace(" ", "_"), safe="")
            + "/monthly/"
            + days[0].replace("-", "")
            + "/"
            + days[-1].replace("-", "")
        )
        try:
            vals = get(link, cache).get("items", [])
        except HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            vals = []
        total = next(
            (
                x["views"]
                for x in vals
                if x["timestamp"][:8] == days[0].replace("-", "")
                and type(x.get("views")) is int
                and x["views"] >= 0
            ),
            None,
        )
        return q, (total, link)

    gaps = [
        q for q, pg in pages.items() if not all(type((pg.get("pageviews") or {}).get(d)) is int for d in days)
    ]
    with ThreadPoolExecutor(4) as executor:
        fallback = dict(executor.map(monthly, gaps))
    excluded = Counter()
    rows, views, review = [], {}, []
    overrides = {r["poi_id"]: r for r in csv.DictReader((HERE / "reviews.csv").open(encoding="utf-8"))}
    for q, e in sorted(items.items()):
        g = max(indexed[q], key=lambda x: len(x.get("description", "")), default={})
        wp = pages.get(q, {})
        name = clean(e.get("labels", {}).get("ru", {}).get("value", "") or g.get("name", ""))
        desc = clean(e.get("descriptions", {}).get("ru", {}).get("value", ""))
        lead = clean(wp.get("extract", ""))
        coords = [c for c in values(e, "P625") if c.get("globe", "").endswith("/Q2")]
        kinds = {v["id"] for v in values(e, "P31") if isinstance(v, dict) and "id" in v}
        cat = editorial.get(q) or classify(name, kinds, g.get("type"))
        override = overrides.get(q, {})
        cat = override.get("category") or cat
        close = values(e, "P576") + values(e, "P3999")
        reason = None
        if override.get("action") == "exclude":
            reason = "editorial_exclusion"
        elif not name or not coords or not cat:
            reason = "no_name_coordinate_or_tourist_type"
        elif BURIAL.search(name):
            reason = "burial"
        elif (
            any(v.get("time", "")[1:11] <= days[-1] for v in close)
            or DEFUNCT.search(desc)
            or DEFUNCT.search(lead[:200])
        ):
            reason = "historical_closed_or_demolished"
        elif not (55.12 <= coords[0]["latitude"] <= 56.06 and 36.78 <= coords[0]["longitude"] <= 38.02):
            reason = "outside_moscow_envelope"
        if reason:
            excluded[reason] += 1
            continue
        coords = coords[0]
        linked = wp.get("title", "")
        counts = wp.get("pageviews", {}) or {}
        series = [counts.get(day) for day in days]
        complete = all(type(x) is int and x >= 0 for x in series)
        total, metric_url = (sum(series), "") if complete else fallback.get(q, (None, ""))
        if total is not None:
            views[q] = (series, total, "daily_sum" if complete else "monthly_api", metric_url)
        guide_source = "https://ru.wikivoyage.org/w/index.php?oldid=" + str(g["guide_rev"]) if g else ""
        website = next((v for v in values(e, "P856") if v.startswith(("https://", "http://"))), "")
        addresses = values(e, "P6375")
        address = next((v["text"] for v in addresses if v.get("language") == "ru"), g.get("address", ""))
        article_url = "https://ru.wikipedia.org/w/index.php?oldid=" + str(wp["lastrevid"]) if linked else ""
        note = clean(g.get("description", ""))
        row = {
            "poi_id": q,
            "name": name,
            "category": cat,
            "latitude": round(coords["latitude"], 6),
            "longitude": round(coords["longitude"], 6),
            "description": desc,
            "article_intro": lead,
            "guide_note": note,
            "address": address,
            "website": website,
            "hours_as_listed": g.get("hours", ""),
            "price_as_listed": g.get("price", ""),
            "guide_lastedit": g.get("lastedit", ""),
            "wikidata_url": urls(q) + "?oldid=" + str(e["lastrevid"]),
            "article_url": article_url,
            "article_title": linked,
            "guide_url": guide_source,
            "guide_district": g.get("guide_title", "").removeprefix("Москва/"),
            "views_month": total if total is not None else "",
            "views_source": "daily_sum" if complete else ("monthly_api" if total is not None else ""),
            "types": "|".join(sorted(kinds)),
            "cohort": "reserve",
        }
        if not (len(lead) >= 90 and total is not None) or override.get("action") == "hold":
            row["cohort"] = "supplement"
        rows.append(row)
    # Same normalized name and category within 200 m may represent a building/node pair.
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda x: (x["cohort"] == "supplement", not bool(x["guide_url"]), x["poi_id"])):
        norm = " ".join(re.findall(r"[а-яa-z0-9]+", r["name"].lower().replace("ё", "е")))
        key = (r["category"], norm)
        duplicates = groups[key]
        if any(
            math.hypot(
                (r["latitude"] - other["latitude"]) * 111000, (r["longitude"] - other["longitude"]) * 62500
            )
            < 200
            for other in duplicates
        ):
            r["cohort"] = "duplicate"
        else:
            duplicates.append(r)
    # Representative stratified sampling without using relevance labels or article traffic for selection.
    for cat in TAX:
        cohort = sorted(
            (r for r in rows if r["category"] == cat and r["cohort"] == "reserve"),
            key=lambda r: (
                r["poi_id"] not in editorial,
                not bool(r["guide_url"]),
                hashlib.sha256(("travelmind-v3|" + r["poi_id"]).encode()).hexdigest(),
            ),
        )
        category_cap = min(cap, 32) if cat in {"faith", "walk"} else cap
        for r in cohort[:category_cap]:
            r["cohort"] = "benchmark"
    # Retain traceable, geocoded guide listings with no matched benchmark entity for future curation.
    catalog_ids = {r["poi_id"] for r in rows} | set(overrides)
    for g in listings:
        if g.get("wdid") in catalog_ids or BURIAL.search(g["name"]):
            continue
        try:
            lat, lon = float(g["lat"]), float(g["long"])
        except (KeyError, ValueError):
            continue
        if not (55.12 <= lat <= 56.06 and 36.78 <= lon <= 38.02):
            continue
        review.append(
            {
                "name": clean(g["name"]),
                "wikidata_id": g.get("wdid", ""),
                "guide_type": g["type"],
                "latitude": lat,
                "longitude": lon,
                "description": clean(g.get("description", "")),
                "address": g.get("address", ""),
                "district": g["guide_title"],
                "guide_url": "https://ru.wikivoyage.org/w/index.php?oldid=" + str(g["guide_rev"]),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "places.csv", rows)
    write_csv(
        output / "pageviews.csv",
        [
            {
                "poi_id": q,
                "views_month": t,
                "source": method,
                "metric_url": url,
                **dict(zip(days, daily, strict=True)),
            }
            for q, (daily, t, method, url) in sorted(views.items())
        ],
    )
    if review:
        write_csv(output / "guide_review.csv", review)
    audit = {
        "period": month,
        "source_entities": len(items),
        "guide_listings": len(listings),
        "cap_per_category": cap,
        "faith_and_walk_cap": min(cap, 32),
        "benchmark_coverage": {
            f: sum(bool(r[f]) for r in rows if r["cohort"] == "benchmark")
            for f in (
                "article_url",
                "guide_url",
                "article_intro",
                "address",
                "website",
                "hours_as_listed",
                "price_as_listed",
                "views_source",
            )
        },
        "exclusions": dict(excluded),
        "cohorts": dict(Counter(r["cohort"] for r in rows)),
        "benchmark_categories": dict(
            sorted(Counter(r["category"] for r in rows if r["cohort"] == "benchmark").items())
        ),
        "guide_review_rows": len(review),
        "wd_discovery": {k: len(v) for k, v in selected.items()},
    }
    (output / "catalog_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--month", required=True, help="A complete YYYY-MM inside the MediaWiki pageviews window"
    )
    parser.add_argument("--cap", type=int, default=65)
    a = parser.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        parser.error("Use a new empty output directory for a new snapshot.")
    a.cache.mkdir(parents=True, exist_ok=True)
    build(a.cache, a.output, a.month, a.cap)
