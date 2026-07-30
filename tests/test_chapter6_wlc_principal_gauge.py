from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic import chapter6_wlc_principal_gauge as principal_gauge
from chromonic.chapter6_wlc_principal_gauge import (
    chapter6_principal_projector_multilinear_bound,
    evaluate_chapter6_wlc_modal_perturbation_budget,
    evaluate_chapter6_wlc_one_high_principal_response,
    evaluate_chapter6_wlc_principal_eigenjet,
    evaluate_chapter6_wlc_principal_gauge,
)
from chromonic.chapter6_interaction_tail import (
    evaluate_chapter6_high_mode_generator_embedding,
)


def test_principal_gauge_is_exact_under_scalar_normalization():
    generator = np.array([[2.0, 0.3], [0.3, -1.0]])
    result = evaluate_chapter6_wlc_principal_gauge(
        generator,
        lambda_effective=2.7,
        interaction_embedding=0.4,
        energy_radius=0.1,
    )

    assert result.closed
    assert result.principal_gauge_identity_closed
    assert result.gauge_identity_error <= 32 * np.finfo(float).eps * 3.0
    assert result.reduced_lambda == pytest.approx(
        2.7 - result.principal_eigenvalue
    )
    assert result.uniform_angular_gap_lower == pytest.approx(
        result.angular_spectral_gap - 0.08
    )
    assert not result.fixed_mass_tensor_certified
    assert not result.continuum_source_enclosed


def test_modal_perturbation_budget_closes_high_mode_angular_domain():
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=2.74598432547,
        angular_excluded_scale=0.7,
        low_maximum_degree=6,
        finite_maximum_degree=60,
        terminal_degree=4096,
    )
    result = evaluate_chapter6_wlc_modal_perturbation_budget(
        high,
        source_angular_gap=1.5453070030993445,
        full_interaction_embedding=2.0292267479275656,
        energy_radius=0.012319963762320953,
    )

    assert result.closed
    assert result.finite_high_field_radius_upper == pytest.approx(
        result.energy_radius * high.finite_embedding_upper
    )
    assert result.continuum_high_field_radius_upper == pytest.approx(
        result.energy_radius * high.continuum_embedding_upper
    )
    assert result.total_high_field_radius_upper == pytest.approx(
        result.energy_radius * high.total_embedding_upper
    )
    assert result.full_field_radius == pytest.approx(0.025)
    assert result.high_uniform_angular_gap_lower == pytest.approx(
        result.source_angular_gap
        - 2.0 * result.total_high_field_radius_upper
    )
    assert result.full_uniform_angular_gap_lower == pytest.approx(
        result.source_angular_gap - 2.0 * result.full_field_radius
    )
    assert result.total_high_embedding_subordinate
    assert result.p8_l60_generator_embedding_certified
    assert result.larger_than_l60_generator_tail_certified
    assert not result.finite_low_tensor_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_modal_perturbation_budget_rejects_inconsistent_or_exhausted_domain():
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=2.75,
        angular_excluded_scale=0.7,
        low_maximum_degree=6,
        finite_maximum_degree=60,
        terminal_degree=400,
    )

    with pytest.raises(ValueError, match="dominate"):
        evaluate_chapter6_wlc_modal_perturbation_budget(
            high,
            source_angular_gap=2.0,
            full_interaction_embedding=0.5 * high.total_embedding_upper,
            energy_radius=0.01,
        )
    with pytest.raises(ValueError, match="exhausts"):
        evaluate_chapter6_wlc_modal_perturbation_budget(
            high,
            source_angular_gap=0.01,
            full_interaction_embedding=2.0,
            energy_radius=0.1,
        )


def test_modal_perturbation_budget_closed_rejects_promoted_tensor_claim():
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=2.75,
        angular_excluded_scale=0.7,
        low_maximum_degree=6,
        finite_maximum_degree=60,
        terminal_degree=400,
    )
    result = evaluate_chapter6_wlc_modal_perturbation_budget(
        high,
        source_angular_gap=2.0,
        full_interaction_embedding=2.0,
        energy_radius=0.01,
    )

    assert not replace(result, finite_low_tensor_certified=True).closed


def test_transverse_semigroup_bound_controls_commuting_exact_derivatives():
    generator = np.diag([0.0, -2.0])
    result = principal_gauge.evaluate_chapter6_wlc_transverse_semigroup_bound(
        generator,
        interaction_embedding=1.0,
        energy_radius=0.1,
    )

    assert result.closed
    assert result.uniform_angular_gap_lower == pytest.approx(1.8)
    assert result.transient_decay_rate > 0.0
    assert result.resolvent_margin > 0.0
    for length in (1, 2, 10):
        for order in range(5):
            exact = length**order * math.exp(-2.0 * length)
            bound = principal_gauge.chapter6_transverse_semigroup_derivative_bound(
                result,
                chain_length=length,
                order=order,
            )
            assert exact <= bound


def test_transverse_semigroup_bound_rejects_invalid_contour_geometry():
    generator = np.diag([0.0, -2.0])

    with pytest.raises(ValueError, match="contour_fraction"):
        principal_gauge.evaluate_chapter6_wlc_transverse_semigroup_bound(
            generator,
            interaction_embedding=1.0,
            energy_radius=0.1,
            analytic_fraction=0.3,
            contour_fraction=0.5,
        )


def test_transverse_semigroup_derivative_bound_validates_order_and_length():
    result = principal_gauge.evaluate_chapter6_wlc_transverse_semigroup_bound(
        np.diag([0.0, -2.0]),
        interaction_embedding=1.0,
        energy_radius=0.1,
    )

    with pytest.raises(ValueError, match="chain_length"):
        principal_gauge.chapter6_transverse_semigroup_derivative_bound(
            result,
            chain_length=0,
            order=1,
        )
    with pytest.raises(ValueError, match="order"):
        principal_gauge.chapter6_transverse_semigroup_derivative_bound(
            result,
            chain_length=1,
            order=5,
        )


def test_dimension_free_transverse_bound_controls_commuting_mixed_derivatives():
    result = (
        principal_gauge.evaluate_chapter6_wlc_dimension_free_transverse_bound(
            uniform_spectral_gap_lower=2.0,
            analytic_fraction=0.1,
        )
    )

    assert result.closed
    assert result.projector_leakage_upper == pytest.approx(0.25)
    assert result.semigroup_prefactor == pytest.approx(1.25)
    assert result.transverse_decay_rate > 0.0
    for length in (1, 2, 10):
        for order in range(5):
            norms = (1.0,) * order
            exact = length**order * math.exp(-2.0 * length)
            bound = (
                principal_gauge
                .chapter6_dimension_free_transverse_mixed_derivative_bound(
                    result,
                    chain_length=length,
                    direction_operator_norms=norms,
                )
            )
            assert exact <= bound


def test_dimension_free_transverse_bound_rejects_exhausted_complex_disk():
    with pytest.raises(ValueError, match="positive transverse decay"):
        principal_gauge.evaluate_chapter6_wlc_dimension_free_transverse_bound(
            uniform_spectral_gap_lower=2.0,
            analytic_fraction=0.24,
        )


def test_dimension_free_transverse_mixed_bound_validates_inputs():
    result = (
        principal_gauge.evaluate_chapter6_wlc_dimension_free_transverse_bound(
            uniform_spectral_gap_lower=2.0,
            analytic_fraction=0.1,
        )
    )

    with pytest.raises(ValueError, match="chain_length"):
        principal_gauge.chapter6_dimension_free_transverse_mixed_derivative_bound(
            result,
            chain_length=0,
            direction_operator_norms=(1.0,),
        )
    with pytest.raises(ValueError, match="zero through four"):
        principal_gauge.chapter6_dimension_free_transverse_mixed_derivative_bound(
            result,
            chain_length=1,
            direction_operator_norms=(1.0,) * 5,
        )


def test_uniform_principal_derivative_bounds_have_kato_scaling():
    result = evaluate_chapter6_wlc_principal_gauge(
        np.diag([0.0, 2.0]),
        lambda_effective=3.0,
        interaction_embedding=0.5,
        energy_radius=0.1,
    )
    gap = 2.0 - 0.1

    assert result.uniform_angular_gap_lower == pytest.approx(gap)
    assert result.reduced_resolvent_norm_upper == pytest.approx(1.0 / gap)
    assert result.principal_derivative_upper_bounds == pytest.approx(
        (
            0.5,
            2 * 0.5**2 / gap,
            12 * 0.5**3 / gap**2,
            120 * 0.5**4 / gap**3,
        )
    )


def test_principal_eigenjet_matches_exact_two_by_two_second_order():
    gap = 3.0
    off_diagonal = 0.4
    generator = np.diag([0.0, gap])
    direction = np.array([[0.2, off_diagonal], [off_diagonal, -0.1]])
    result = evaluate_chapter6_wlc_principal_eigenjet(generator, direction)

    assert result.closed
    assert result.eigenvalue_derivatives[0] == pytest.approx(-0.1)
    assert result.eigenvalue_derivatives[1] == pytest.approx(
        2.0 * off_diagonal**2 / gap
    )
    assert result.maximum_coefficient_residual < 1e-12
    assert result.transverse_gauge_error < 1e-12
    assert result.projector_identity_residual < 1e-12
    assert result.projector_eigen_residual < 1e-12
    assert all(
        abs(value) <= bound
        for value, bound in zip(
            result.eigenvalue_derivatives,
            result.derivative_upper_bounds,
        )
    )
    assert all(
        value <= bound
        for value, bound in zip(
            result.projector_derivative_norms,
            result.projector_derivative_upper_bounds,
        )
    )


def test_spectral_reduced_resolvent_matches_explicit_sum_without_matmul():
    eigenvalues = np.asarray([-5.0, -1.0, 2.0])
    eigenvectors, _ = np.linalg.qr(
        np.asarray(
            [
                [1.0, 2.0, 3.0],
                [0.5, -1.0, 4.0],
                [2.0, 0.25, -0.5],
            ]
        )
    )
    inverse_gaps = np.zeros_like(eigenvalues)
    inverse_gaps[:-1] = 1.0 / (eigenvalues[-1] - eigenvalues[:-1])
    expected = sum(
        inverse_gaps[index]
        * np.outer(eigenvectors[:, index], eigenvectors[:, index])
        for index in range(len(eigenvalues) - 1)
    )

    with np.errstate(all="raise"):
        actual = principal_gauge._spectral_reduced_resolvent(
            eigenvectors,
            inverse_gaps,
        )

    assert actual == pytest.approx(expected, rel=1e-14, abs=1e-14)
    assert np.all(np.isfinite(actual))


def test_principal_eigenjet_exposes_endpoint_projector_derivatives():
    result = evaluate_chapter6_wlc_principal_eigenjet(
        np.diag([0.0, 2.0]),
        np.asarray([[0.0, 1.0], [1.0, 0.0]]),
    )

    assert result.projector_endpoint_derivatives == pytest.approx(
        (0.0, 0.5, 0.0, -4.5),
        rel=1e-12,
        abs=1e-12,
    )


def test_projector_bounds_use_optimized_half_gap_riesz_contour():
    result = evaluate_chapter6_wlc_principal_gauge(
        np.diag([0.0, 2.0]),
        lambda_effective=3.0,
        interaction_embedding=0.5,
        energy_radius=0.1,
    )
    ratio = 0.5 / 1.9

    assert result.principal_projector_derivative_upper_bounds == pytest.approx(
        (2 * ratio, 8 * ratio**2, 48 * ratio**3, 384 * ratio**4)
    )


def test_projector_mixed_bound_charges_one_high_mode_factor():
    high = 0.718335285742859
    full = 2.0292267479275656
    gap = 1.4953070030993445

    bound = chapter6_principal_projector_multilinear_bound(
        (high, full, full, full),
        gap,
    )

    assert bound == pytest.approx(
        384.0 * high * full**3 / gap**4
    )
    assert 460.0 < bound < 462.0


def test_one_high_principal_response_uses_sharp_uniform_gap():
    high = 0.718335285742859
    full = 2.0292267479275656
    gap = 1.3690089808940404
    target = 2701.73608171408

    result = evaluate_chapter6_wlc_one_high_principal_response(
        high_interaction_embedding=high,
        full_interaction_embedding=full,
        uniform_spectral_gap_lower=gap,
        mixed_fourth_response_target=target,
    )

    assert result.projector_derivative_upper_bounds == pytest.approx(tuple(
        chapter6_principal_projector_multilinear_bound(
            (high,) + (full,) * (order - 1),
            gap,
        )
        for order in range(1, 5)
    ))
    assert result.principal_derivative_upper_bounds == pytest.approx((
        high,
        2.0 * high * full / gap,
        4.0 * full * result.projector_derivative_upper_bounds[1],
        8.0 * full * result.projector_derivative_upper_bounds[2],
    ))
    assert result.projector_derivative_upper_bounds[3] == pytest.approx(
        656.1829937778383
    )
    assert result.principal_derivative_upper_bounds[3] < target
    assert result.projector_fourth_budget_positive
    assert result.principal_fourth_budget_positive
    assert not result.fixed_mass_tensor_certified
    assert result.closed


@pytest.mark.parametrize(
    ("norms", "gap", "message"),
    [
        ((), 1.0, "one through four"),
        ((1.0,) * 5, 1.0, "one through four"),
        ((1.0, -1.0), 1.0, "nonnegative"),
        ((1.0,), 0.0, "positive"),
    ],
)
def test_projector_mixed_bound_rejects_invalid_inputs(norms, gap, message):
    with pytest.raises((TypeError, ValueError), match=message):
        chapter6_principal_projector_multilinear_bound(norms, gap)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"generator": np.eye(2)}, "simple principal"),
        (
            {
                "generator": np.diag([0.0, 1.0]),
                "interaction_embedding": 10.0,
                "energy_radius": 0.1,
            },
            "exhausts",
        ),
    ],
)
def test_principal_gauge_rejects_missing_gap(kwargs, message):
    arguments = {
        "generator": np.diag([0.0, 2.0]),
        "lambda_effective": 3.0,
        "interaction_embedding": 0.5,
        "energy_radius": 0.1,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        evaluate_chapter6_wlc_principal_gauge(**arguments)


def test_closed_rejects_promoted_tensor_claim():
    result = evaluate_chapter6_wlc_principal_gauge(
        np.diag([0.0, 2.0]),
        lambda_effective=3.0,
        interaction_embedding=0.5,
        energy_radius=0.1,
    )

    assert not replace(result, fixed_mass_tensor_certified=True).closed
