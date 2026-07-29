from dataclasses import replace

from scripts import check_chapter6_wlc_all_degree_multihigh_ledger as checker


def test_smoke_ledger_closes_multihigh_but_not_continuum(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.finite_plus_tail_fixed_mass_c2_upper < row.normalized_c2_target
    assert row.full_fixed_mass_c3_upper < row.normalized_c3_target
    assert row.full_fixed_mass_c4_upper < row.normalized_c4_target
    assert row.full_p2468_ball_all_degree_c2_enclosed
    assert row.full_p2468_ball_fixed_mass_c3_enclosed
    assert row.full_p2468_ball_fixed_mass_c4_enclosed
    assert row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p16_plus_multihigh_sector_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_multihigh_ledger_rejects_continuum_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
