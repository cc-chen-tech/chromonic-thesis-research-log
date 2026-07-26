from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from scripts import check_chapter6_wlc_all_degree_c34_cover as checker


def test_all_degree_c34_cover_smoke_closes_ball_only(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == 478
    assert row.retained_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.maximum_normalized_c3_upper < row.normalized_c3_target
    assert row.maximum_normalized_c4_upper < row.normalized_c4_target
    assert row.minimum_fixed_mass_spectral_gap_lower > 0.0
    assert row.minimum_mass_susceptibility_lower > 0.0
    assert len(row.maximum_c4_multiplier_coefficient_uppers) == 4
    assert row.enriched_tail_transport_data_complete
    assert row.full_p2468_ball_all_degree_c34_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_all_degree_c34_enclosed=1" in output
    assert "full_p16_plus_multihigh_sector_enclosed=0" in output


def test_all_degree_c34_cover_rejects_terminal_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p16_plus_multihigh_sector_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_enriched_gzip_artifact_replays_all_478_leaves():
    path = Path(
        "data/processed/chapter6-all-degree-c34/"
        "chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz"
    )

    outcomes = checker._load_checkpoint(path)

    assert len(outcomes) == 478
    assert all(checker._outcome_passes(outcome) for outcome in outcomes.values())
