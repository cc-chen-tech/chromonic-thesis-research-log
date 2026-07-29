from __future__ import annotations

from dataclasses import replace
import gzip
import json

from scripts import check_chapter6_wlc_all_degree_c2_cover as checker


def test_all_degree_c2_checkpoint_keeps_latest_matching_certificate(tmp_path):
    checkpoint = tmp_path / "all-degree-c2.jsonl"
    bounds = ((-1.0, 0.0),) * 4
    first = {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
        "bounds_key": checker._bounds_key(bounds),
        "normalized_c2_upper": 2.0,
    }
    latest = {**first, "normalized_c2_upper": 1.0}
    wrong = {
        **first,
        "certificate_id": "wrong",
        "normalized_c2_upper": 0.0,
    }
    checkpoint.write_text(
        "\n".join(map(json.dumps, (first, wrong, latest))) + "\n",
        encoding="utf-8",
    )

    loaded = checker._load_checkpoint(checkpoint)

    assert loaded[checker._bounds_key(bounds)]["normalized_c2_upper"] == 1.0


def test_all_degree_c2_checkpoint_accepts_explicit_certificate_id(tmp_path):
    checkpoint = tmp_path / "p12-plus-c2.jsonl"
    bounds = ((-1.0, 0.0),) * 4
    expected = {
        "certificate_id": "chapter6-p12-plus-c2-test",
        "bounds_key": checker._bounds_key(bounds),
        "normalized_c2_upper": 1.0,
    }
    checkpoint.write_text(json.dumps(expected) + "\n", encoding="utf-8")

    loaded = checker._load_checkpoint(
        checkpoint,
        certificate_id="chapter6-p12-plus-c2-test",
    )

    assert loaded[checker._bounds_key(bounds)] == expected


def test_all_degree_c2_checkpoint_replays_gzip_artifact(tmp_path):
    checkpoint = tmp_path / "all-degree-c2.jsonl.gz"
    bounds = ((-1.0, 0.0),) * 4
    expected = {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
        "bounds_key": checker._bounds_key(bounds),
        "normalized_c2_upper": 1.0,
    }
    with gzip.open(checkpoint, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(expected) + "\n")

    loaded = checker._load_checkpoint(checkpoint)

    assert loaded[checker._bounds_key(bounds)] == expected


def test_all_degree_c2_high_degrees_accept_lower_even_cutoff():
    assert checker._high_degrees(
        minimum_high_degree=12,
        basis_maximum_degree=60,
    ) == tuple(range(12, 121, 2))


def test_all_degree_c2_cover_smoke_closes_finite_ball_only(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == 478
    assert row.initial_task_count == 478
    assert row.high_degrees == tuple(range(16, 121, 2))
    assert row.gaunt_selection_limit == 120
    assert row.gaunt_selection_tail_zero
    assert (
        row.ordered_exponential_backend
        == checker.CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
    )
    assert row.every_retained_leaf_enclosed
    assert row.full_p2468_ball_all_degree_c2_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_all_degree_c2_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_all_degree_c2_cover_uses_distinct_certificate():
    assert "all-degree" in checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID
    assert "quadratic-v1" in (
        checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID
    )


def test_all_degree_c2_cover_rejects_claim_boundary_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_coercivity=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
