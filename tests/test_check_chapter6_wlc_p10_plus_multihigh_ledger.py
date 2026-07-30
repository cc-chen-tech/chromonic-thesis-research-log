from dataclasses import replace

from scripts import check_chapter6_wlc_p10_plus_multihigh_ledger as checker


def test_p10_plus_smoke_ledger_closes_sector_not_continuum(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == 478
    assert row.complete_c2_sector_upper < row.mixed_fourth_target
    assert row.complete_c3_sector_upper < row.mixed_fourth_target
    assert row.complete_c4_sector_upper < row.mixed_fourth_target
    assert row.full_p10_plus_multihigh_sector_enclosed
    assert not row.nonzero_p10_base_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p10_plus_multihigh_sector_enclosed=1" in output
    assert "nonzero_p10_base_enclosed=0" in output
    assert "continuum_source_enclosed=0" in output


def test_p10_plus_ledger_rejects_broad_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_coercivity=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
