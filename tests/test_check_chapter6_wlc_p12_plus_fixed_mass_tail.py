from dataclasses import replace

from scripts import check_chapter6_wlc_p12_plus_fixed_mass_tail as checker


def test_p12_plus_smoke_closes_angular_tail_but_not_continuum(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.minimum_high_degree == 12
    assert row.finite_angular_maximum_degree == 120
    assert row.exterior_angular_minimum_degree == 122
    assert row.infinite_chain_length_sum_certified
    assert row.fixed_mass_total_normalized_c3_upper < row.normalized_c3_target
    assert row.fixed_mass_total_normalized_c4_upper < row.normalized_c4_target
    assert row.p12_plus_fixed_mass_tail_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "minimum_high_degree=12" in output
    assert "finite_angular_maximum_degree=120" in output
    assert "exterior_angular_minimum_degree=122" in output
    assert "infinite_chain_length_sum_certified=1" in output
    assert "p12_plus_fixed_mass_tail_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_p12_plus_tail_rejects_continuum_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
