from dataclasses import replace

from scripts import check_chapter6_wlc_p12_plus_multihigh_ledger as checker


def test_p12_plus_ledger_uses_leafwise_tail_transport():
    assert checker.tail_checker.__name__.endswith(
        "check_chapter6_wlc_p12_plus_leafwise_tail"
    )


def test_p12_plus_smoke_ledger_closes_sector_not_continuum(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.minimum_high_degree == 12
    assert row.fixed_mass_total_normalized_c2_upper < row.normalized_c2_target
    assert row.fixed_mass_total_normalized_c3_upper < row.normalized_c3_target
    assert row.fixed_mass_total_normalized_c4_upper < row.normalized_c4_target
    assert row.full_p12_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p12_plus_multihigh_sector_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_p12_plus_ledger_rejects_continuum_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_coercivity=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
