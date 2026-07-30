from dataclasses import replace
from pathlib import Path

from scripts import check_chapter6_wlc_p12_plus_c2_cover as checker


def test_p12_plus_c2_artifact_replays_all_leaves():
    artifact = Path(
        "data/processed/chapter6-p12-plus-c2/"
        "chapter6_p12_plus_c2_cover_v1.jsonl.gz"
    )

    outcomes = checker.base_checker._load_checkpoint(
        artifact,
        certificate_id=checker.CHAPTER6_P12_PLUS_C2_CERTIFICATE_ID,
    )

    assert len(outcomes) == 478
    assert all(
        checker.base_checker._outcome_passes(
            outcome,
            float(outcome["normalized_c2_target"]),
        )
        for outcome in outcomes.values()
    )


def test_p12_plus_c2_smoke_closes_only_finite_ball(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.minimum_high_degree == 12
    assert row.high_degrees == tuple(range(12, 121, 2))
    assert row.high_generator_square_sum_upper > 0.0
    assert row.maximum_normalized_c2_upper < row.normalized_c2_target
    assert row.p12_plus_full_c2_enclosed
    assert not row.p12_plus_fixed_mass_tail_enclosed
    assert not row.continuum_source_enclosed

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "p12_plus_full_c2_enclosed=1" in output
    assert "p12_plus_fixed_mass_tail_enclosed=0" in output


def test_p12_plus_c2_rejects_tail_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p12_plus_fixed_mass_tail_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
