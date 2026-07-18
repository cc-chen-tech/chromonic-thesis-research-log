import math

import numpy as np
import pytest

from scripts.check_chapter6_wlc_shifted_occupation import _authoritative_roots
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_barta_eigenvalue_bound,
    evaluate_chapter6_continuum_occupation_bound,
    evaluate_chapter6_continuum_occupation_radius,
    evaluate_chapter6_heat_trace_bound,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
)


@pytest.fixture(scope="module")
def corrected_degree_sixty_root():
    return _authoritative_roots()[60]


def test_barta_trial_quotient_and_grid_enclosure_close(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    result = evaluate_chapter6_barta_eigenvalue_bound(
        root,
        trial_parameter=4.5,
        grid_points=20001,
        decimal_precision=50,
    )
    state = root.result.state
    mu = np.asarray(result.grid_nodes)
    field = np.asarray(state.field_coefficients) @ np.vstack(
        [
            math.sqrt(2.0 * degree + 1.0)
            * np.polynomial.legendre.Legendre.basis(int(degree))(mu)
            for degree in state.basis.degrees[1:]
        ]
    )
    a = result.trial_parameter
    trial = (
        2.0 * a
        + (4.0 * a * a - 6.0 * a) * mu**2
        - 4.0 * a * a * mu**4
    ) / (2.0 * state.propagator.persistence_length)
    quotient = trial - field
    expected_field_derivative = float(
        np.sum(
            np.abs(state.field_coefficients)
            * np.sqrt(2.0 * state.basis.degrees[1:] + 1.0)
            * state.basis.degrees[1:]
            * (state.basis.degrees[1:] + 1.0)
            / 2.0
        )
    )

    assert np.max(np.abs(result.trial_quotient_values - quotient)) < 2e-12
    assert result.sampled_maximum == pytest.approx(
        np.max(quotient),
        abs=2e-12,
    )
    assert result.field_derivative_bound == pytest.approx(
        expected_field_derivative,
        rel=2e-14,
    )
    assert result.eigenvalue_upper_bound == pytest.approx(
        result.sampled_maximum
        + result.grid_lipschitz_allowance
        + result.arithmetic_allowance,
        rel=2e-14,
    )
    assert (
        result.sampled_maximum
        < result.eigenvalue_upper_bound
        < root.result.lambda_effective
    )
    assert result.closed
    assert not result.grid_nodes.flags.writeable
    assert not result.trial_quotient_values.flags.writeable


def test_barta_upper_bound_leaves_shifted_l60_spectral_margin(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    result = evaluate_chapter6_barta_eigenvalue_bound(root)
    state = root.result.state
    source = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    shifted_lambda = root.result.lambda_effective - source.field_linf_tail_bound

    assert result.eigenvalue_upper_bound > state.propagator.dominant_eigenvalue
    assert shifted_lambda - result.eigenvalue_upper_bound > 0.15


def test_heat_trace_bound_encloses_direct_even_sum() -> None:
    result = evaluate_chapter6_heat_trace_bound(
        persistence_length=10.0,
        smoothing_time=0.6,
        terminal_degree=80,
        decimal_precision=50,
    )
    direct = float(
        sum(
            (2 * degree + 1)
            * math.exp(-0.6 * degree * (degree + 1) / 10.0)
            for degree in range(0, 402, 2)
        )
    )
    expected_remainder = (
        2.0 * 81.0
        + 1.0
        + 10.0 / 0.6
    ) * math.exp(-0.6 * 81.0 * 82.0 / 10.0)

    assert result.partial_sum < result.trace_upper_bound
    assert direct <= result.trace_upper_bound
    assert result.remainder_bound == pytest.approx(
        expected_remainder,
        rel=2e-14,
    )
    assert result.closed
    assert not result.summed_degrees.flags.writeable
    assert not result.summands.flags.writeable


def test_heat_trace_decreases_with_smoothing_time() -> None:
    bounds = [
        evaluate_chapter6_heat_trace_bound(
            persistence_length=10.0,
            smoothing_time=value,
            terminal_degree=80,
        )
        for value in (0.4, 0.6, 0.8)
    ]

    assert all(bound.closed for bound in bounds)
    assert np.all(np.diff([bound.trace_upper_bound for bound in bounds]) < 0.0)


@pytest.mark.parametrize(
    ("function_name", "replacement", "error"),
    [
        ("barta", {"trial_parameter": True}, TypeError),
        ("barta", {"trial_parameter": 0.0}, ValueError),
        ("barta", {"grid_points": True}, TypeError),
        ("barta", {"grid_points": 2}, ValueError),
        ("barta", {"decimal_precision": True}, TypeError),
        ("barta", {"decimal_precision": 29}, ValueError),
        ("heat", {"persistence_length": True}, TypeError),
        ("heat", {"persistence_length": 0.0}, ValueError),
        ("heat", {"smoothing_time": False}, TypeError),
        ("heat", {"smoothing_time": -0.1}, ValueError),
        ("heat", {"terminal_degree": 81}, ValueError),
        ("heat", {"decimal_precision": 20}, ValueError),
    ],
)
def test_continuum_enclosures_reject_invalid_controls(
    corrected_degree_sixty_root,
    function_name,
    replacement,
    error,
) -> None:
    if function_name == "barta":
        arguments = dict(
            root=corrected_degree_sixty_root,
            trial_parameter=4.5,
            grid_points=101,
            decimal_precision=50,
        )
        function = evaluate_chapter6_barta_eigenvalue_bound
    else:
        arguments = dict(
            persistence_length=10.0,
            smoothing_time=0.6,
            terminal_degree=80,
            decimal_precision=50,
        )
        function = evaluate_chapter6_heat_trace_bound
    arguments.update(replacement)

    with pytest.raises(error):
        function(**arguments)


def test_continuum_occupation_convolutions_match_direct_quadrature(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    result = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=source.field_linf_tail_bound,
        angular_excluded_scale=0.7,
    )
    nodes, weights = np.polynomial.legendre.leggauss(256)

    for length, observed in enumerate(
        result.finite_convolution_integrals,
        start=1,
    ):
        breakpoints = sorted(
            {
                0.0,
                float(length),
                min(float(length), result.switch_time),
                max(0.0, length - result.switch_time),
            }
        )
        expected = 0.0
        for lower, upper in zip(breakpoints[:-1], breakpoints[1:]):
            contour = (
                0.5 * (upper - lower) * nodes
                + 0.5 * (upper + lower)
            )
            left = np.minimum(
                np.exp(result.potential_upper_exponent * contour),
                result.decay_prefactor
                * np.exp(-result.spectral_decay_rate * contour),
            )
            right_time = length - contour
            right = np.minimum(
                np.exp(result.potential_upper_exponent * right_time),
                result.decay_prefactor
                * np.exp(-result.spectral_decay_rate * right_time),
            )
            expected += float(
                0.5 * (upper - lower) * np.dot(weights, left * right)
            )
        assert observed == pytest.approx(expected, rel=2e-12, abs=2e-12)


def test_continuum_occupation_geometric_tail_matches_direct_sum(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    result = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=source.field_linf_tail_bound,
        angular_excluded_scale=0.7,
    )
    lengths = np.arange(result.tail_start_length, 10001, dtype=float)
    ratios = np.exp(-result.spectral_decay_rate * lengths)

    assert result.geometric_first_moment == pytest.approx(
        np.sum(lengths * ratios),
        rel=2e-12,
    )
    assert result.geometric_second_moment == pytest.approx(
        np.sum(lengths**2 * ratios),
        rel=2e-12,
    )
    expected_finite = math.exp(-0.3) * sum(
        length * integral
        for length, integral in enumerate(
            result.finite_convolution_integrals,
            start=1,
        )
    )
    expected_tail = math.exp(-0.3) * (
        result.convolution_tail_constant * result.geometric_first_moment
        + result.decay_prefactor**2 * result.geometric_second_moment
    )
    assert result.finite_length_contribution == pytest.approx(expected_finite)
    assert result.infinite_tail_contribution == pytest.approx(expected_tail)
    assert result.raw_occupation_cap == pytest.approx(
        expected_finite + expected_tail
    )


def test_continuum_l60_occupation_is_contractive_without_transfer_cutoff(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    result = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=source.field_linf_tail_bound,
        angular_excluded_scale=0.7,
    )

    assert result.shifted_spectral_margin > 0.15
    assert result.tail_start_length == math.ceil(2.0 * result.switch_time)
    assert result.raw_occupation_cap > 0.0
    assert result.p2_density_cap == pytest.approx(
        result.raw_occupation_cap / state.target_molecular_density
    )
    assert result.contraction_ratio == pytest.approx(
        result.p2_density_cap / result.contraction_threshold
    )
    assert result.contraction_ratio < 0.5
    assert result.reference_transfer_enclosed
    assert not result.low_projection_certified
    assert not result.source_specific_p2_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
    assert result.closed


def test_continuum_occupation_worsens_monotonically_with_field_error(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    bounds = [
        evaluate_chapter6_continuum_occupation_bound(
            root,
            field_error_bound=source.field_linf_tail_bound + extra,
            angular_excluded_scale=0.7,
            barta_grid_points=5001,
        )
        for extra in (0.0, 0.02, 0.04)
    ]

    assert np.all(np.diff([bound.shifted_spectral_margin for bound in bounds]) < 0)
    assert np.all(np.diff([bound.raw_occupation_cap for bound in bounds]) > 0)
    assert np.all(np.diff([bound.contraction_ratio for bound in bounds]) > 0)


def test_continuum_occupation_radius_brackets_contraction_crossing(
    corrected_degree_sixty_root,
) -> None:
    root = corrected_degree_sixty_root
    state = root.result.state
    source = chapter6_axisymmetric_source_tail_bound(
        60,
        state.target_molecular_density,
        0.7,
    )
    result = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=source.field_linf_tail_bound,
        angular_excluded_scale=0.7,
        maximum_low_mode_error=0.12,
        radius_tolerance=1e-7,
        barta_grid_points=5001,
    )

    assert result.radius_lower_bound > 0.04
    assert result.radius_upper_bound >= result.radius_lower_bound
    assert result.radius_upper_bound - result.radius_lower_bound <= 1e-7
    assert result.lower_contraction < 1.0
    assert result.upper_contraction >= 1.0
    assert result.radius_closed
    assert not result.low_projection_certified


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"field_error_bound": True}, TypeError),
        ({"field_error_bound": -0.1}, ValueError),
        ({"angular_excluded_scale": False}, TypeError),
        ({"angular_excluded_scale": 0.0}, ValueError),
        ({"smoothing_time": -0.1}, ValueError),
        ({"heat_terminal_degree": 81}, ValueError),
    ],
)
def test_continuum_occupation_rejects_invalid_controls(
    corrected_degree_sixty_root,
    replacement,
    error,
) -> None:
    arguments = dict(
        root=corrected_degree_sixty_root,
        field_error_bound=0.05,
        angular_excluded_scale=0.7,
        barta_grid_points=101,
    )
    arguments.update(replacement)

    with pytest.raises(error):
        evaluate_chapter6_continuum_occupation_bound(**arguments)
