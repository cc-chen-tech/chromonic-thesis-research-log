from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from scripts import check_chapter6_wlc_source_contraction as source_checker
from scripts import check_chapter6_wlc_low_tensor as tensor_checker
from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_mixed_fourth_response_target,
    evaluate_chapter6_wlc_fixed_mass_response_tensor,
    evaluate_chapter6_wlc_low_tensor_remainder_target,
)


@pytest.fixture(scope="module")
def corrected_degree_sixty_root():
    return source_checker._authoritative_l60_root()


@pytest.fixture(scope="module")
def four_direction_tensor(corrected_degree_sixty_root):
    return evaluate_chapter6_wlc_fixed_mass_response_tensor(
        corrected_degree_sixty_root,
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
        direction_count=4,
        tensor_steps=(3e-4, 1e-4),
        response_jacobian_steps=(3e-6, 1e-6),
        mass_tolerance=1e-12,
    )


@pytest.fixture(scope="module")
def tensor_checker_smoke_row():
    return tensor_checker._evaluate_authoritative_row(full=False)


def test_fixed_mass_response_tensor_closes_reduced_direction_diagnostic(
    four_direction_tensor,
) -> None:
    result = four_direction_tensor
    mode_count = result.source.result.state.basis.maximum_degree // 2

    assert result.direction_degrees.tolist() == [2, 4, 6, 8]
    assert result.tensor_steps.tolist() == pytest.approx([3e-4, 1e-4])
    assert result.response_jacobian_steps.tolist() == pytest.approx(
        [3e-6, 1e-6]
    )
    assert result.tensor_estimates.shape == (2, mode_count, mode_count, 4)
    assert result.slice_operator_norms.shape == (2, 4)
    assert result.maximum_mass_residual < 1e-10
    assert np.all(result.slice_operator_norms > 0.0)
    assert 0.25 < result.slice_operator_norms[-1, 0] < 0.5
    assert np.all(np.diff(result.slice_operator_norms[-1]) < 0.0)
    assert result.slice_cauchy_bounds[-1] == pytest.approx(
        np.linalg.norm(result.slice_operator_norms[-1])
    )
    assert result.tensor_frobenius_norms[-1] >= result.slice_cauchy_bounds[-1]
    assert result.maximum_tensor_permutation_defect < 1e-4
    assert result.step_spread_allowance < 1e-2
    assert result.finite_tensor_diagnostic_closed
    assert not result.finite_low_tensor_certified
    assert not result.finite_low_block_certified
    assert not result.continuum_source_enclosed

    promoted = replace(result, finite_low_tensor_certified=True)
    assert promoted.finite_low_tensor_certified
    assert not promoted.closed


def test_low_tensor_remainder_target_uses_energy_radius(
    four_direction_tensor,
) -> None:
    target = evaluate_chapter6_wlc_low_tensor_remainder_target(
        four_direction_tensor,
        working_field_radius=0.07,
        total_interaction_embedding=2.02922674793,
        low_response_variation_budget=0.345773256870,
    )

    assert target.working_energy_radius == pytest.approx(
        0.07 / 2.02922674793
    )
    assert target.linear_variation_diagnostic == pytest.approx(
        four_direction_tensor.finite_tensor_norm_upper_diagnostic
        * target.working_energy_radius
    )
    assert target.outward_remainder_allowance == pytest.approx(
        0.345773256870 - target.linear_variation_diagnostic
    )
    assert target.outward_tensor_variation_allowance == pytest.approx(
        target.outward_remainder_allowance / target.working_energy_radius
    )
    assert target.outward_remainder_allowance > 0.3
    assert target.outward_tensor_variation_allowance > 9.0
    assert target.remainder_target_positive
    assert not target.finite_low_tensor_certified
    assert not target.finite_low_block_certified
    assert not target.continuum_source_enclosed


def test_mixed_fourth_response_target_uses_exact_taylor_quadratic_form():
    result = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=0.012319963762320953,
        outward_tensor_variation_allowance=28.3361150295,
        pure_low_fourth_tensor_upper=754.80607229,
    )
    matrix = np.array(
        [
            [
                result.pure_low_fourth_tensor_upper,
                result.mixed_fourth_tensor_target,
            ],
            [
                result.mixed_fourth_tensor_target,
                result.mixed_fourth_tensor_target,
            ],
        ]
    )

    assert result.closed
    assert result.taylor_integral_factor == pytest.approx(0.5)
    assert result.maximum_quadratic_tensor_eigenvalue == pytest.approx(
        np.linalg.eigvalsh(matrix)[-1]
    )
    assert result.maximum_quadratic_tensor_eigenvalue == pytest.approx(
        result.quadratic_tensor_ceiling
    )
    assert (
        result.taylor_integral_factor
        * result.working_energy_radius
        * result.maximum_quadratic_tensor_eigenvalue
        <= result.outward_tensor_variation_allowance
        * (1.0 + 2e-15)
    )
    assert result.mixed_fourth_tensor_target > 2700.0
    assert result.mixed_fourth_tensor_target > (
        result.triangle_mixed_tensor_target
    )
    assert not result.mixed_fourth_response_certified
    assert not result.finite_low_tensor_certified


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"working_energy_radius": 0.0}, ValueError),
        ({"outward_tensor_variation_allowance": True}, TypeError),
        ({"pure_low_fourth_tensor_upper": -1.0}, ValueError),
        (
            {
                "pure_low_fourth_tensor_upper": (
                    2.0 * 28.3361150295 / 0.012319963762320953
                )
            },
            ValueError,
        ),
    ],
)
def test_mixed_fourth_response_target_rejects_invalid_or_exhausted_budget(
    replacement,
    error,
):
    arguments = {
        "working_energy_radius": 0.012319963762320953,
        "outward_tensor_variation_allowance": 28.3361150295,
        "pure_low_fourth_tensor_upper": 754.80607229,
    }
    arguments.update(replacement)

    with pytest.raises(error):
        evaluate_chapter6_wlc_mixed_fourth_response_target(**arguments)


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"direction_count": 0}, ValueError),
        ({"direction_count": True}, TypeError),
        ({"tensor_steps": (1e-4,)}, ValueError),
        ({"tensor_steps": (1e-4, 3e-4)}, ValueError),
        ({"mass_tolerance": 0.0}, ValueError),
    ],
)
def test_low_tensor_rejects_invalid_controls(
    corrected_degree_sixty_root,
    replacement,
    error,
) -> None:
    arguments = {
        "root": corrected_degree_sixty_root,
        "beta_stacking_energy": 0.3,
        "angular_excluded_scale": 0.7,
        "maier_saupe_strength": 0.4,
        "direction_count": 2,
        "tensor_steps": (3e-4, 1e-4),
        "response_jacobian_steps": (3e-6, 1e-6),
        "mass_tolerance": 1e-12,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_wlc_fixed_mass_response_tensor(**arguments)


def test_low_tensor_checker_smoke_closes(tensor_checker_smoke_row) -> None:
    assert tensor_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda full: tensor_checker_smoke_row,
    ) == 0


def test_low_tensor_checker_rejects_claim_promotion(
    tensor_checker_smoke_row,
) -> None:
    assert tensor_checker._failed_gate(
        tensor_checker_smoke_row,
        expected_direction_count=4,
        expected_step_count=2,
    ) is None
    assert (
        tensor_checker._failed_gate(
            replace(tensor_checker_smoke_row, continuum_source_enclosed=True),
            expected_direction_count=4,
            expected_step_count=2,
        )
        == "claim_boundary"
    )
