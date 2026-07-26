from __future__ import annotations

from dataclasses import replace

from scripts.check_chapter5_wlc_sharp_high_resolvent import (
    _smoke_row,
    failed_gate,
    main,
)


def test_sharp_high_resolvent_smoke_replays_closed_channels(capsys):
    assert main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out

    assert "sharp_source_gap_lower=1.13474841377359" in output
    assert "uniform_ball_gap_lower=1.12674841324255" in output
    assert "high_row_resolvent_upper=0.450784018600611" in output
    assert "principal_fourth_upper=572.604771569523" in output
    assert "projector_fourth_upper=508.192214730248" in output
    assert "principal_projector_channels_certified=true" in output
    assert "transverse_fixed_mass_certified=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed" in output


def test_sharp_high_resolvent_checker_rejects_claim_promotion():
    row = replace(_smoke_row(), continuum_coercivity=True)

    assert failed_gate(row, expected_authoritative=False) == "claim_boundary"
