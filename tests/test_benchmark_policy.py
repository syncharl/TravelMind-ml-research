import copy
import json
from types import SimpleNamespace

import pytest

from travelmind_ml import benchmark


def summary(e0, e1, e2, e3):
    return {variant: {"NDCG@10": score} for variant, score in zip(("E0", "E1", "E2", "E3"), (e0, e1, e2, e3))}


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ((0.20, 0.20, 0.51, 0.44), "E2"),  # E3 beating rules is insufficient.
        ((0.50, 0.51, 0.52, 0.529), "E0"),  # Prefer the simplest close model.
        ((0.20, 0.30, 0.50, 0.53), "E3"),  # Exactly 0.03 justifies complexity.
        ((0.20, 0.30, 0.50, 0.529), "E2"),
        ((0.50, 0.50, 0.50, 0.50), "E0"),
        ((0.40, 0.43, 0.42, 0.41), "E1"),
    ],
)
def test_dev_selection_compares_all_baselines(scores, expected):
    assert benchmark.select_model(summary(*scores)) == expected


def test_test_rejects_dev_choice_without_selecting_another_model():
    frozen = {
        "selection": {
            "selected_model": "E3",
            "policy": benchmark.SELECTION_POLICY,
            "dev_summary": summary(0.2, 0.3, 0.4, 0.5),
        }
    }
    unchanged = copy.deepcopy(frozen)
    result = benchmark.confirm_selection(summary(0.2, 0.3, 0.51, 0.44), frozen)
    assert result["status"] == "rejected"
    assert result["selected_model"] == "E3"
    assert frozen == unchanged
    assert benchmark.confirm_selection(summary(0.2, 0.3, 0.4, 0.5), frozen)["status"] == "confirmed"


def test_fingerprints_are_relative_posix_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = SimpleNamespace(
        pois="data/pois.csv",
        profiles="data/profiles.csv",
        judgements="data/judgements.csv",
        split_file="data/split.json",
        config="configs/ranker.yaml",
        taxonomy="configs/taxonomy.yaml",
        adjudication="data/adjudication.csv",
        embeddings="data/embeddings",
    )
    expected_paths = {value for key, value in vars(args).items() if key != "embeddings"}
    expected_paths.add("data/embeddings/manifest.json")
    for path in expected_paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(path, encoding="utf-8")
    relative = benchmark.input_fingerprint(args)
    args.pois = str(tmp_path / args.pois)
    args.embeddings = str(tmp_path / args.embeddings)
    assert benchmark.input_fingerprint(args) == relative
    assert set(relative) == expected_paths
    assert all("\\" not in path for path in relative)


def test_legacy_windows_freeze_still_blocks_repeat_test(tmp_path, monkeypatch):
    args = SimpleNamespace(freeze_file=str(tmp_path / "freeze.json"))
    frozen = {"fingerprint": {"data\\embeddings\\manifest.json": "same"}}
    (tmp_path / "freeze.json").write_text(json.dumps(frozen), encoding="utf-8")
    monkeypatch.setattr(
        benchmark, "input_fingerprint", lambda args: {"data/embeddings/manifest.json": "same"}
    )
    assert benchmark.claim_test(args) == frozen
    marker = (tmp_path / "freeze.test-access.json").read_bytes()
    with pytest.raises(ValueError, match="already used"):
        benchmark.claim_test(args)
    assert (tmp_path / "freeze.test-access.json").read_bytes() == marker
    assert json.loads((tmp_path / "freeze.json").read_text(encoding="utf-8")) == frozen


@pytest.fixture
def dev_evidence(runtime, profile, tmp_path, monkeypatch):
    profiles = {"q_dev": profile, "q_test": profile}
    split = {"dev": ["q_dev"], "test": ["q_test"]}
    labels = {query: {poi.poi_id: i % 4 for i, poi in enumerate(runtime.pois)} for query in profiles}
    rows, metrics = benchmark.evaluate(
        runtime.ranker, runtime.pois, runtime.embeddings, {"q_dev": profile}, labels
    )
    fingerprint = {"configs/ranker.yaml": "config-v2", "configs/taxonomy.yaml": "taxonomy-v2"}
    report = {"split": "dev", "fingerprint": fingerprint, "per_query": rows, "summary": metrics}
    args = SimpleNamespace(freeze_file=str(tmp_path / "freeze.json"), dev_report=str(tmp_path / "dev.json"))

    def inputs(args, *, load_model=True):
        assert load_model is False, "Freezing must not load or query the embedding model"
        return runtime.pois, runtime.embeddings, {}, profiles, split, labels, runtime.ranker

    monkeypatch.setattr(benchmark, "benchmark_inputs", inputs)
    monkeypatch.setattr(benchmark, "input_fingerprint", lambda args: fingerprint)
    return args, report


def write_report(args, report):
    from pathlib import Path

    Path(args.dev_report).write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


def test_freeze_locks_verified_dev_choice_and_policy(dev_evidence):
    from pathlib import Path

    args, report = dev_evidence
    write_report(args, report)
    benchmark.freeze(args)
    frozen = benchmark.claim_test(args)
    assert frozen["schema_version"] == 2
    assert frozen["selection"]["selected_model"] == benchmark.select_model(report["summary"])
    assert frozen["selection"]["selected_on"] == "dev"
    assert frozen["selection"]["policy"] == benchmark.SELECTION_POLICY
    assert frozen["selection"]["dev_report_sha256"] == benchmark.sha256(args.dev_report)
    before = Path(args.freeze_file).read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        benchmark.freeze(args)
    assert Path(args.freeze_file).read_bytes() == before


@pytest.mark.parametrize(
    "corruption", ["test", "fingerprint", "missing_row", "duplicate_row", "ranks", "metric", "summary"]
)
def test_freeze_rejects_invalid_dev_evidence(dev_evidence, corruption):
    from pathlib import Path

    args, report = dev_evidence
    report = copy.deepcopy(report)
    if corruption == "test":
        report["split"] = "test"
    elif corruption == "fingerprint":
        report["fingerprint"]["configs/taxonomy.yaml"] = "changed"
    elif corruption == "missing_row":
        report["per_query"].pop()
    elif corruption == "duplicate_row":
        report["per_query"][-1] = report["per_query"][0]
    elif corruption == "ranks":
        report["per_query"][0]["ranked_poi_ids"] = ["unknown"]
    elif corruption == "metric":
        report["per_query"][0]["NDCG@10"] = 2
    elif corruption == "summary":
        report["summary"]["E3"]["NDCG@10"] = 2
    write_report(args, report)
    with pytest.raises(ValueError):
        benchmark.freeze(args)
    assert not Path(args.freeze_file).exists()
