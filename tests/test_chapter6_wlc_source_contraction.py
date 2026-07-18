from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_continuum_occupation as continuum_checker
from scripts import check_chapter6_wlc_source_contraction as source_checker
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
    evaluate_chapter6_continuum_occupation_radius,
)
from chromonic.chapter6_wlc_source_contraction import (
    chapter6_fixed_density_schur_complement,
    chapter6_positive_block_operator_bound,
    evaluate_chapter6_fixed_density_susceptibility_block,
    evaluate_chapter6_source_contraction_ball_target,
    evaluate_chapter6_source_contraction_budget,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
)


@pytest.fixture(scope="module")
def corrected_degree_sixty_root():
    return continuum_checker.shifted_checker._authoritative_roots()[60]


def test_fixed_density_schur_complement_matches_direct_elimination() -> None:
    jacobian = np.array(
        [
            [2.0, 0.4, 0.3],
            [0.1, 1.5, -0.2],
            [0.6, -0.5, -4.0],
        ]
    )

    reduced = chapter6_fixed_density_schur_complement(jacobian)
    expected = jacobian[:2, :2] - np.outer(
        jacobian[:2, 2],
        jacobian[2, :2],
    ) / jacobian[2, 2]

    assert np.allclose(reduced, expected, rtol=0.0, atol=1e-15)


def test_positive_block_bound_is_sharp_for_rank_one_blocks() -> None:
    low = 0.32
    high = 0.08

    cross, total = chapter6_positive_block_operator_bound(low, high)
    matrix = np.array([[low, cross], [cross, high]])

    assert cross == pytest.approx(math.sqrt(low * high))
    assert total == pytest.approx(low + high)
    assert np.linalg.eigvalsh(matrix)[0] == pytest.approx(0.0, abs=1e-15)
    assert np.linalg.norm(matrix, ord=2) == pytest.approx(total)


def test_l60_fixed_density_response_is_symmetric_positive_and_contractive(
    corrected_degree_sixty_root,
) -> None:
    result = evaluate_chapter6_fixed_density_susceptibility_block(
        corrected_degree_sixty_root,
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
        jacobian_steps=(3e-6, 1e-6, 3e-7),
    )

    assert result.maximum_degree == 60
    assert result.root_max_abs_residual < 1e-10
    assert result.mass_slopes.shape == (3,)
    assert np.all(result.mass_slopes < -7.0)
    assert result.response_norms.shape == (3,)
    assert result.response_norm_upper_bound == pytest.approx(
        max(result.response_norms)
        + result.step_spread_allowance
        + result.arithmetic_allowance
    )
    assert result.maximum_symmetry_error < 1e-8
    assert result.minimum_response_eigenvalue > -1e-8
    assert 0.316 < result.response_norm_upper_bound < 0.318
    assert result.center_response_contractive
    assert result.finite_block_closed
    assert not result.finite_low_block_certified


def test_l60_budget_combines_positive_blocks_without_promoting_source(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source_tail = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=0.7,
        barta_grid_points=5001,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=0.7,
        maximum_low_mode_error=0.12,
        radius_tolerance=1e-6,
        barta_grid_points=5001,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
    )
    result = evaluate_chapter6_source_contraction_budget(
        low,
        source_tail,
        occupation,
        radius,
    )

    assert result.high_response_bound == pytest.approx(
        occupation.contraction_ratio
    )
    assert result.cross_block_bound == pytest.approx(
        math.sqrt(result.low_response_bound * result.high_response_bound)
    )
    assert result.center_block_operator_bound == pytest.approx(
        result.low_response_bound + result.high_response_bound
    )
    assert result.center_block_operator_bound < 0.65
    assert result.tail_interaction_mass == pytest.approx(
        source_tail.field_linf_tail_bound
    )
    assert result.total_interaction_embedding_squared == pytest.approx(
        2.0
        * 0.7
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + 0.4 * state.target_molecular_density
    )
    assert result.total_interaction_embedding == pytest.approx(
        math.sqrt(result.total_interaction_embedding_squared)
    )
    assert result.candidate_field_error_bound == pytest.approx(
        result.total_interaction_embedding
        * result.candidate_energy_error_bound
    )
    assert result.candidate_multiplier_error_bound == pytest.approx(
        result.candidate_field_error_bound
    )
    assert result.candidate_total_generator_error_bound == pytest.approx(
        2.0 * result.candidate_field_error_bound
    )
    assert result.positive_block_reduction_closed
    assert result.center_contraction_budget_closed
    assert not result.candidate_radius_subordinate
    assert not result.finite_low_block_certified
    assert not result.low_projection_certified
    assert not result.source_specific_p2_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity

    promoted = replace(result, continuum_source_enclosed=True)
    assert promoted.continuum_source_enclosed
    assert not promoted.closed


def test_source_contraction_ball_target_exposes_exact_low_variation_budget(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source_tail = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    base = evaluate_chapter6_continuum_occupation_bound(
        root,
        0.0,
        0.7,
        barta_grid_points=5001,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        0.0,
        0.7,
        maximum_low_mode_error=0.12,
        radius_tolerance=1e-6,
        barta_grid_points=5001,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        0.3,
        0.7,
        0.4,
    )
    budget = evaluate_chapter6_source_contraction_budget(
        low,
        source_tail,
        base,
        radius,
    )
    working_radius = 0.04
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        root,
        2.0 * working_radius,
        0.7,
        barta_grid_points=5001,
    )
    target = evaluate_chapter6_source_contraction_ball_target(
        budget,
        neighborhood,
        working_radius,
    )

    assert target.high_response_on_ball == pytest.approx(
        neighborhood.contraction_ratio
    )
    assert target.working_energy_radius == pytest.approx(
        working_radius / budget.total_interaction_embedding
    )
    assert target.invariance_contraction_ceiling == pytest.approx(
        1.0
        - budget.tail_energy_residual_bound / target.working_energy_radius
    )
    assert target.allowable_uniform_low_response == pytest.approx(
        target.invariance_contraction_ceiling
        - target.high_response_on_ball
    )
    assert target.low_response_variation_budget == pytest.approx(
        target.allowable_uniform_low_response
        - budget.low_response_bound
    )
    assert not target.target_open
    assert not target.finite_low_block_certified
    assert not target.continuum_source_enclosed


@pytest.mark.parametrize(
    ("function_name", "replacement", "error"),
    [
        ("schur", {"jacobian": np.ones((2, 3))}, ValueError),
        ("schur", {"jacobian": np.diag([1.0, 1.0, 0.0])}, ValueError),
        ("positive", {"low_block_bound": -0.1}, ValueError),
        ("positive", {"high_block_bound": True}, TypeError),
        ("block", {"jacobian_steps": (1e-6,)}, ValueError),
        ("block", {"jacobian_steps": (1e-6, 1e-6)}, ValueError),
        ("block", {"angular_excluded_scale": 0.0}, ValueError),
    ],
)
def test_source_contraction_rejects_invalid_inputs(
    corrected_degree_sixty_root,
    function_name,
    replacement,
    error,
) -> None:
    if function_name == "schur":
        arguments = {"jacobian": np.eye(3)}
        arguments.update(replacement)
        function = chapter6_fixed_density_schur_complement
    elif function_name == "positive":
        arguments = {"low_block_bound": 0.2, "high_block_bound": 0.1}
        arguments.update(replacement)
        function = chapter6_positive_block_operator_bound
    else:
        arguments = {
            "root": corrected_degree_sixty_root,
            "beta_stacking_energy": 0.3,
            "angular_excluded_scale": 0.7,
            "maier_saupe_strength": 0.4,
            "jacobian_steps": (3e-6, 1e-6, 3e-7),
        }
        arguments.update(replacement)
        function = evaluate_chapter6_fixed_density_susceptibility_block

    with pytest.raises(error):
        function(**arguments)


def test_source_contraction_checker_smoke_closes() -> None:
    assert source_checker.main(["--mode", "smoke"]) == 0


def test_source_contraction_checker_full_records_corrected_obstruction() -> None:
    assert source_checker.main(["--mode", "full"]) == 0


def test_source_contraction_checker_rejects_claim_promotion() -> None:
    row, _ = source_checker._evaluate_authoritative_row(60, None)

    assert source_checker._failed_gate(row, expected_maximum_degree=60) is None
    assert row.working_radius == pytest.approx(
        source_checker.CHAPTER6_SOURCE_CONTRACTION_WORKING_RADIUS
    )
    assert row.low_response_variation_budget < 0.0
    assert not row.ball_target_open
    assert (
        source_checker._failed_gate(
            replace(row, continuum_source_enclosed=True),
            expected_maximum_degree=60,
        )
        == "claim_boundary"
    )
    assert (
        source_checker._failed_gate(
            replace(
                row,
                center_block_operator_bound=(
                    row.center_block_operator_bound + 0.05
                ),
            ),
            expected_maximum_degree=60,
        )
        == "positive_block_identity"
    )
