import copy
import numpy as np
import pytest

from travelmind_ml.moscow_v3 import evaluation as ev, ranking as rk, study


def test_frozen_inputs_and_blinding():
    ev.validate()
    pois, profiles = rk.data()
    runs = rk.read_json(rk.BASE / "data/rankings.json")
    cfg = rk.read_json(rk.BASE / "protocol.json")
    groups = {}
    for split in ("dev", "test"):
        entries = ev.pool_for(split, pois, profiles, runs, cfg)
        groups[split] = {profiles[r["q"]]["scenario_family"] for r in entries}
        assert sum(r["repeat"] for r in entries) >= len(entries) * 0.2
        for r in entries[:5]:
            card = ev.human_card(r, pois, profiles)
            assert not {"profile_id", "poi_id", "variant", "rank", "views_month", "split"}.intersection(card)
        q = entries[0]["q"]
        assert set(p for m in runs[q].values() for p in m) <= {r["p"] for r in entries if r["q"] == q}
    assert groups["dev"].isdisjoint(groups["test"])


def test_diversity_noninferiority_and_missing_grade():
    cfg = rk.read_json(rk.BASE / "protocol.json") | {"bootstrap_samples": 100}
    pois = {str(i): {"category": str(i // 10) if i < 10 else str(i)} for i in range(20)}
    original = list(pois)[:10]
    diverse = list(pois)[10:]
    runs = {"x": {m: (diverse if m == "E2_MMR" else original) for m in cfg["variants"]}}
    rel = {"x": {p: int(p in original) * 3 for p in pois}}
    result = ev.compare(pois, runs, rel, cfg)
    assert result["effects"]["H3D_div"]["point_meets"]
    assert not result["point_thresholds_met"]["H3D"]
    del rel["x"]["19"]
    with pytest.raises(ValueError, match="Unjudged"):
        ev.compare(pois, runs, rel, cfg)


def test_expansion_and_mmr():
    concepts = [["test", ["театр"], "драма"]]
    assert rk.concepts_for("Без театра. Хочу прогулку", concepts, 2, [0.9]) == []
    assert rk.concepts_for("В какой театр зайти?", concepts, 2, [0.9]) == [0]
    cfg = rk.read_json(rk.BASE / "protocol.json")
    ids = rk.mmr(np.arange(16), np.linspace(1, 0, 16), np.eye(16), np.array(["same"] * 16), cfg)
    assert ids == list(range(10))


def test_blank_pilot_and_censored_medians(tmp_path):
    study.prepare(tmp_path)
    assert study.summarize(tmp_path)["time_reduction"] is None
    cfg = rk.read_json(rk.BASE / "protocol.json")
    for a in study.allocation(cfg):
        r = copy.copy(a)
        r.update(
            release=rk.sha(rk.BASE / "manifest.json"),
            status="timeout" if r["arm"] == "manual" else "accepted",
            elapsed_seconds=900 if r["arm"] == "manual" else 360,
            places=["1", "2", "3"],
        )
        rk.dump(tmp_path / "userstudy/events" / f"{r['participant']}-{r['period']}.json", r)
    report = study.summarize(tmp_path)
    assert report["time_reduction"] is None
    assert report["status"] == "median_unidentified_due_to_censoring"


def test_study_checks_event_release(tmp_path):
    study.prepare(tmp_path)
    cfg = rk.read_json(rk.BASE / "protocol.json")
    event = study.allocation(cfg)[0] | {
        "status": "accepted",
        "elapsed_seconds": 50,
        "places": ["A", "B", "C"],
    }
    path = tmp_path / "userstudy/events/event.json"
    for release in (None, "another-release"):
        rk.dump(path, event | {"release": release})
        with pytest.raises(ValueError, match="Unexpected or duplicate session"):
            study.summarize(tmp_path)
    rk.dump(path, event | {"release": rk.release_fingerprint()})
    assert study.summarize(tmp_path)["registered_sessions"] == 1
