import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_harmonic_localization import (
    evaluate_chapter6_harmonic_localized_projector_bound,
    evaluate_chapter6_harmonic_localized_principal_first_derivative,
    evaluate_chapter6_harmonic_localized_principal_higher_derivative,
    evaluate_chapter6_harmonic_localized_principal_second_derivative,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_wlc_high_resolvent_bound,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)


def _working_ball_high_resolvent():
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )
    return evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        operator_ball_radius=0.01,
    )


def test_localized_projector_bound_uses_one_high_resolvent_pair() -> None:
    high = _working_ball_high_resolvent()
    high_norm = 0.2
    low_norms = (1.1, 1.2, 1.3)
    result = evaluate_chapter6_harmonic_localized_projector_bound(
        high,
        low_maximum_degree=20,
        high_minimum_degree=42,
        high_direction_norm=high_norm,
        other_direction_norms=low_norms,
    )

    full = high.full_resolvent_norm_upper
    row = high.high_row_resolvent_norm_upper
    pair = 2.0 * full * row + row**2
    expected = (
        math.factorial(4)
        * high.contour_radius
        * pair
        * full**3
        * high_norm
        * math.prod(low_norms)
    )
    generic = (
        math.factorial(4)
        * high.contour_radius
        * full**5
        * high_norm
        * math.prod(low_norms)
    )

    assert result.derivative_order == 4
    assert result.localized_resolvent_pair_prefactor == pytest.approx(pair)
    assert result.generic_resolvent_pair_prefactor == pytest.approx(full**2)
    assert result.projector_derivative_bound == pytest.approx(expected)
    assert result.generic_projector_derivative_bound == pytest.approx(generic)
    assert result.localization_ratio == pytest.approx(pair / full**2)
    assert result.projector_derivative_bound < result.generic_projector_derivative_bound
    assert result.harmonic_support_separated
    assert result.high_resolvent_consumed
    assert result.closed


def test_localized_projector_bound_supports_orders_one_through_four() -> None:
    high = _working_ball_high_resolvent()
    rows = [
        evaluate_chapter6_harmonic_localized_projector_bound(
            high,
            low_maximum_degree=20,
            high_minimum_degree=44,
            high_direction_norm=0.2,
            other_direction_norms=(1.0,) * count,
        )
        for count in range(4)
    ]

    assert [row.derivative_order for row in rows] == [1, 2, 3, 4]
    assert all(row.closed for row in rows)
    assert all(0.0 < row.localization_ratio < 1.0 for row in rows)


def test_localized_principal_first_derivative_uses_projector_tail() -> None:
    high = _working_ball_high_resolvent()
    direction_norm = 0.2
    result = evaluate_chapter6_harmonic_localized_principal_first_derivative(
        high,
        low_maximum_degree=20,
        high_minimum_degree=42,
        high_direction_norm=direction_norm,
    )

    q = high.high_projector_row_norm_upper
    factor = 2.0 * q * math.sqrt(1.0 - q**2) + q**2
    assert result.principal_high_tail_norm_upper == pytest.approx(q)
    assert result.localization_factor == pytest.approx(factor)
    assert result.first_derivative_bound == pytest.approx(
        factor * direction_norm
    )
    assert result.first_derivative_bound < direction_norm
    assert result.harmonic_support_separated
    assert result.principal_tail_consumed
    assert result.closed


def test_localized_principal_second_derivative_uses_reduced_high_row() -> None:
    high = _working_ball_high_resolvent()
    high_norm = 0.2
    other_norm = 1.3
    result = evaluate_chapter6_harmonic_localized_principal_second_derivative(
        high,
        low_maximum_degree=20,
        high_minimum_degree=42,
        high_direction_norm=high_norm,
        other_direction_norm=other_norm,
    )

    reduced = 1.0 / high.uniform_gap_lower
    tail = high.high_projector_row_norm_upper
    low_norm = math.sqrt(1.0 - tail**2)
    response = high.high_row_resolvent_norm_upper * low_norm + reduced * tail
    expected = 2.0 * response * high_norm * other_norm
    generic = 2.0 * reduced * high_norm * other_norm
    assert result.reduced_resolvent_norm_upper == pytest.approx(reduced)
    assert result.localized_state_response_factor == pytest.approx(response)
    assert result.second_derivative_bound == pytest.approx(expected)
    assert result.generic_second_derivative_bound == pytest.approx(generic)
    assert result.localization_ratio == pytest.approx(response / reduced)
    assert result.second_derivative_bound < result.generic_second_derivative_bound
    assert result.reduced_high_row_consumed
    assert result.closed


@pytest.mark.parametrize("derivative_order", (3, 4))
def test_localized_principal_higher_derivative_uses_finite_rank_projector_pairing(
    derivative_order: int,
) -> None:
    high = _working_ball_high_resolvent()
    high_norm = 0.2
    other_norm = 1.3
    result = evaluate_chapter6_harmonic_localized_principal_higher_derivative(
        high,
        derivative_order=derivative_order,
        low_maximum_degree=20,
        high_minimum_degree=42,
        high_direction_norm=high_norm,
        other_direction_norms=(other_norm,) * (derivative_order - 1),
    )
    projector = evaluate_chapter6_harmonic_localized_projector_bound(
        high,
        low_maximum_degree=20,
        high_minimum_degree=42,
        high_direction_norm=high_norm,
        other_direction_norms=(other_norm,) * (derivative_order - 2),
    )
    rank_bound = 2 ** (derivative_order - 1)

    assert result.projector_derivative_order == derivative_order - 1
    assert result.projector_rank_upper_bound == rank_bound
    assert result.principal_derivative_bound == pytest.approx(
        rank_bound
        * other_norm
        * projector.projector_derivative_bound
    )
    assert result.generic_principal_derivative_bound == pytest.approx(
        rank_bound
        * other_norm
        * projector.generic_projector_derivative_bound
    )
    assert result.localization_ratio == pytest.approx(
        projector.localization_ratio
    )
    assert (
        result.principal_derivative_bound
        < result.generic_principal_derivative_bound
    )
    assert result.finite_rank_pairing_consumed
    assert result.closed


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"high_resolvent": object()}, TypeError),
        ({"low_maximum_degree": 19}, ValueError),
        ({"high_minimum_degree": 40}, ValueError),
        ({"high_minimum_degree": 41}, ValueError),
        ({"high_direction_norm": True}, TypeError),
        ({"high_direction_norm": -0.1}, ValueError),
        ({"other_direction_norms": (1.0,) * 4}, ValueError),
        ({"other_direction_norms": (1.0, math.inf)}, ValueError),
    ],
)
def test_localized_projector_bound_rejects_invalid_inputs(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "high_resolvent": _working_ball_high_resolvent(),
        "low_maximum_degree": 20,
        "high_minimum_degree": 42,
        "high_direction_norm": 0.2,
        "other_direction_norms": (1.0, 1.0, 1.0),
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_harmonic_localized_projector_bound(**arguments)
