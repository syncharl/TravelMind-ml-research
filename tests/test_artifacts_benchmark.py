import json
import pytest
from travelmind_ml.embeddings import prepare_artifact, load_artifact, DeterministicTestEmbedder
from travelmind_ml.benchmark import load_split, load_judgements
from travelmind_ml.data import load_profiles


def test_corrupt_embeddings_rejected(catalog, tmp_path):
    config, _ = catalog
    path = config.output_root / "final/pois.csv"
    out = tmp_path / "emb"
    prepare_artifact(path, out, DeterministicTestEmbedder())
    load_artifact(path, out)
    (out / "poi_ids.json").write_text("[]")
    with pytest.raises(ValueError):
        load_artifact(path, out)


def test_changed_dataset_rejected(catalog, tmp_path):
    config, _ = catalog
    path = config.output_root / "final/pois.csv"
    out = tmp_path / "emb"
    prepare_artifact(path, out, DeterministicTestEmbedder())
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError):
        load_artifact(path, out)


def test_fixed_split():
    profiles = load_profiles("data/benchmark/profiles.csv")
    split = load_split("data/benchmark/split.json", profiles)
    assert len(split["dev"]) == 28 and len(split["test"]) == 12


def test_leakage_rejected(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"dev": ["q1"], "test": ["q1"]}))
    with pytest.raises(ValueError):
        load_split(path, {"q1": None})


def test_annotation_conflicts(tmp_path):
    path = tmp_path / "judgements.csv"
    path.write_text("query_id,poi_id,relevance,annotator_id\nq1,p1,0,ann_1\nq1,p1,3,ann_2\n")
    with pytest.raises(ValueError, match="adjudication"):
        load_judgements(path, {"q1": None}, {"p1"})


def test_holdout_claim_prevents_reuse_and_changed_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from travelmind_ml import benchmark

    args = SimpleNamespace(freeze_file=str(tmp_path / "freeze.json"))
    (tmp_path / "freeze.json").write_text(json.dumps({"fingerprint": {"dataset": "v1"}}))
    monkeypatch.setattr(benchmark, "input_fingerprint", lambda args: {"dataset": "v2"})
    with pytest.raises(ValueError, match="changed"):
        benchmark.claim_test(args)
    assert not (tmp_path / "freeze.test-access.json").exists()
    monkeypatch.setattr(benchmark, "input_fingerprint", lambda args: {"dataset": "v1"})
    benchmark.claim_test(args)
    with pytest.raises(ValueError, match="already used"):
        benchmark.claim_test(args)


def test_official_evaluation_requires_complete_topk(runtime, profile, tmp_path, monkeypatch):
    from travelmind_ml.benchmark import evaluate

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Unjudged"):
        evaluate(runtime.ranker, runtime.pois, runtime.embeddings, {"q1": profile}, {"q1": {}}, ("E0",))
    missing = json.loads((tmp_path / "reports/additional_annotation_needed.json").read_text())
    assert len(missing) == 8 and all(r["query_id"] == "q1" for r in missing)
