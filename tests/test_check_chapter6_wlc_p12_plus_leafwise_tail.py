from dataclasses import replace
from pathlib import Path

from scripts import check_chapter6_wlc_p12_plus_leafwise_tail as checker


def test_p12_plus_leafwise_tail_artifact_replays_all_leaves():
    artifact = Path(
        "data/processed/chapter6-p12-plus-leafwise-tail/"
        "chapter6_p12_plus_leafwise_tail_v1.jsonl.gz"
    )

    outcomes = checker._load_checkpoint(artifact)

    assert len(outcomes) == 478
    assert all(checker._outcome_passes(outcome) for outcome in outcomes.values())


def test_p12_plus_leafwise_tail_smoke_closes_tail_not_full_c2(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == row.enclosed_leaf_count == 478
    assert row.maximum_fixed_mass_total_normalized_c3_upper < (
        row.normalized_c3_target
    )
    assert row.maximum_fixed_mass_total_normalized_c4_upper < (
        row.normalized_c4_target
    )
    assert row.p12_plus_leafwise_fixed_mass_tail_enclosed
    assert not row.p12_plus_full_c2_enclosed
    assert not row.continuum_source_enclosed

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "p12_plus_leafwise_fixed_mass_tail_enclosed=1" in output
    assert "p12_plus_full_c2_enclosed=0" in output


def test_p12_plus_leafwise_tail_rejects_full_c2_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p12_plus_full_c2_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
