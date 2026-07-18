import math

import numpy as np
import pytest

from scripts.check_chapter6_wlc_shifted_occupation import _authoritative_roots
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_barta_eigenvalue_bound,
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
