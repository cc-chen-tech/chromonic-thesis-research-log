from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from scripts import check_chapter6_wlc_p10_correlated_box as checker


def test_smoke_row_closes_source_adjacent_p10_without_ball_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.p2468_base_cell_enclosed
    assert row.p10_correlated_one_high_tensor_enclosed
    assert row.p10_correlated_frobenius_upper < row.mixed_fourth_target
    assert row.finite_angular_projection_only
    assert not row.omitted_high_coupling_enclosed
    assert not row.p10_full_p2468_ball_enclosed
    assert not row.fixed_mass_tensor_certified
    assert checker.main(["--mode", "smoke"]) == 0
    assert "p10_full_p2468_ball_enclosed=0" in capsys.readouterr().out


def test_checker_rejects_full_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p10_full_p2468_ball_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_smoke_row_supports_p12_without_claim_promotion(capsys):
    row = checker._evaluate_smoke_row(checker.CHAPTER6_P12_DEGREE)

    assert checker._failed_gate(
        row,
        expected_full=False,
        expected_high_degree=checker.CHAPTER6_P12_DEGREE,
    ) is None
    assert row.high_degree == 12
    assert not row.p10_full_p2468_ball_enclosed
    assert checker.main(
        ["--mode", "smoke", "--high-degree", "12"]
    ) == 0
    output = capsys.readouterr().out
    assert "correlated_high_frobenius_upper=" in output
    assert "source_adjacent_high_budget_positive=1" in output
    assert "check=passed: source-adjacent correlated P12 box enclosed" in output


def test_smoke_row_supports_p14_without_claim_promotion():
    row = checker._evaluate_smoke_row(checker.CHAPTER6_P14_DEGREE)

    assert checker._failed_gate(
        row,
        expected_full=False,
        expected_high_degree=checker.CHAPTER6_P14_DEGREE,
    ) is None
    assert row.high_degree == 14
    assert not row.p10_full_p2468_ball_enclosed


def test_finite_projection_degree_domain_reaches_p240_and_fails_closed():
    assert checker._validated_high_degrees((16, 18, 240)) == (16, 18, 240)
    assert checker._evaluate_smoke_row(240).high_degree == 240

    for values in ((14, 14), (15,), (242,), (True,)):
        with pytest.raises((TypeError, ValueError)):
            checker._validated_high_degrees(values)


def test_restricted_high_gaunt_matrices_match_full_extended_basis():
    source = even_legendre_wlc_basis(8, 512)
    extended = even_legendre_wlc_basis(16, 512)
    degrees = (10, 12, 16)

    restricted = checker._restricted_high_gaunt_matrices(source, degrees)

    assert len(restricted) == len(degrees)
    for degree, matrix in zip(degrees, restricted):
        np.testing.assert_allclose(
            matrix,
            extended.gaunt_tensors[
                degree // 2,
                : len(source.degrees),
                : len(source.degrees),
            ],
            rtol=2e-13,
            atol=2e-13,
        )
