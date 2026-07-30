from dataclasses import replace

from scripts.check_chapter5_wlc_p20_relative_tail import (
    _evaluate_full_row,
    _evaluate_smoke_row,
    main,
)


def test_p20_relative_tail_checker_accepts_fail_closed_diagnostic(capsys):
    result = main([], evaluator=_evaluate_smoke_row)

    assert result == 0
    output = capsys.readouterr().out
    assert "explicit_h2_seminorm_upper=" in output
    assert "total_h2_norm_ceiling_lower=" in output
    assert "explicit_h4_graph_norm_upper=" in output
    assert "semigroup_h4_prefactor_ceiling_lower=" in output
    assert "conditional_h2_route_feasible=true" in output
    assert "conditional_h4_route_feasible=true" in output
    assert "semigroup_h4_envelope_enclosed=false" in output
    assert "remote_h2_tail_enclosed=false" in output
    assert "remote_tail_enclosed=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_p20_relative_tail_checker_rejects_remote_promotion(capsys):
    row = replace(
        _evaluate_smoke_row(),
        remote_tail_enclosed=True,
        p20_relative_source_enclosed=True,
    )

    result = main([], evaluator=lambda: row)

    assert result == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out


def test_p20_relative_tail_full_row_does_not_divide_normalized_odf_twice():
    row = _evaluate_full_row()

    # The spectral population already returns q_0 = 1.  At the authoritative
    # P20 center its represented H2 seminorm is about 28.95; dividing the
    # coefficients by rho_N a second time incorrectly lowers it to 12.24.
    assert 28.0 < row.explicit_h2_seminorm_upper < 30.0
