from dataclasses import replace

from scripts import check_chapter6_wlc_p12_plus_c2_cover as checker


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
