"""Checks for paired inference math and archive fingerprint classification."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "analyze_v1", Path(__file__).resolve().parents[1] / "scripts/analyze_v1.py"
)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def row(query, model, value):
    return {"query_id": query, "experiment": model, "NDCG@10": value}


def test_pairs_align_by_id_not_report_order():
    rows = [row("b", "E3", 0.9), row("a", "E2", 0.2), row("b", "E2", 0.8), row("a", "E3", 0.3)]
    ids, left, right = analysis.paired_values(rows, "NDCG@10")
    assert ids == ["a", "b"]
    np.testing.assert_allclose(right - left, [0.1, 0.1])


@pytest.mark.parametrize(
    "rows",
    [
        [row("a", "E2", 0.1), row("a", "E2", 0.2), row("a", "E3", 0.3)],
        [row("a", "E2", 0.1), row("b", "E3", 0.2)],
        [row("a", "E2", float("nan")), row("a", "E3", 0.2)],
        [],
    ],
)
def test_invalid_pairs_cannot_silently_change_sample(rows):
    with pytest.raises(ValueError):
        analysis.paired_values(rows, "NDCG@10")


def test_pair_resampling_preserves_constant_difference_despite_variance():
    # Independent resampling of model scores would yield a nonzero interval width.
    left = np.array([0.0, 0.5, 0.75])
    result = analysis.paired_bootstrap(left, left + 0.125, resamples=1000)
    assert result["ci95_percentile"] == [0.125, 0.125]
    assert result["mean_delta_right_minus_left"] == 0.125
    assert result["wins_right"] == 3


def test_bootstrap_reproducible_and_sign_symmetric():
    left, right = [0.2, 0.8, 0.5, 0.0], [0.7, 0.1, 0.5, 0.2]
    first = analysis.paired_bootstrap(left, right)
    assert first == analysis.paired_bootstrap(left, right)
    reverse = analysis.paired_bootstrap(right, left)
    np.testing.assert_allclose(first["ci95_percentile"], -np.array(reverse["ci95_percentile"])[::-1])
    assert first["ties"] == 1
    assert first["wins_right"] == reverse["wins_left"]


@pytest.mark.parametrize("left,right", [([], []), ([0.2], [0.2, 0.3]), ([np.inf], [0.3])])
def test_bootstrap_rejects_invalid_vectors(left, right):
    with pytest.raises(ValueError):
        analysis.paired_bootstrap(left, right)


def test_line_endings_are_classified_without_modifying_source(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    path = tmp_path / "labels.csv"
    original = b"query_id,relevance\na,2\n"
    path.write_bytes(original)
    crlf_hash = hashlib.sha256(original.replace(b"\n", b"\r\n")).hexdigest()
    check = analysis.fingerprint_check("labels.csv", crlf_hash)
    assert not check["raw_matches"]
    assert check["classification"] == "line_endings_only"
    assert path.read_bytes() == original
    changed_hash = hashlib.sha256(b"query_id,relevance\na,3\n").hexdigest()
    assert (
        analysis.fingerprint_check("labels.csv", changed_hash)["classification"]
        == "content_differs_or_missing"
    )
