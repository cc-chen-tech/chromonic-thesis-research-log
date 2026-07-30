from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
    evaluate_chapter6_arb_symmetric_top_two_enclosure,
    evaluate_chapter6_wlc_sharp_source_gap,
    evaluate_chapter6_wlc_high_resolvent_bound,
    evaluate_chapter6_wlc_nested_high_resolvent_bound,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_source_tail import (
    _axisymmetric_generator,
    evaluate_chapter6_projected_generator_isolation,
)


def _zero_field_isolation():
    return evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )


def test_zero_field_high_resolvent_matches_diffusion_block() -> None:
    isolation = _zero_field_isolation()
    result = evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        contour_fraction=0.5,
    )

    gap = isolation.conditional_exact_gap_lower_bound
    radius = 0.5 * gap
    principal_lower = (
        isolation.projected_top_eigenvalue
        - isolation.total_potential_uncertainty
    )
    high_upper = (
        isolation.high_block_upper_bound
        + isolation.total_potential_uncertainty
    )
    margin = principal_lower - radius - high_upper
    coupling = isolation.total_potential_uncertainty
    full_resolvent = 1.0 / radius
    high_row = (1.0 + coupling * full_resolvent) / margin

    assert result.maximum_degree == 20
    assert result.next_even_degree == 22
    assert result.diffusion_floor == pytest.approx(25.3)
    assert result.contour_radius == pytest.approx(radius)
    assert result.full_resolvent_norm_upper == pytest.approx(full_resolvent)
    assert result.high_block_margin_lower == pytest.approx(margin)
    assert result.low_high_coupling_norm_upper == pytest.approx(coupling)
    assert result.high_row_resolvent_norm_upper == pytest.approx(high_row)
    assert result.high_projector_row_norm_upper == pytest.approx(radius * high_row)
    assert result.diffusion_dominated
    assert result.high_block_resolvent_closed
    assert result.conditional_only
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
    assert result.closed
    assert result.status == "chapter6_wlc_high_resolvent_conditional"


def test_high_resolvent_uses_cross_block_and_tail_uncertainty() -> None:
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=12,
        field_coefficients=np.array(
            [0.05, -0.025, 0.0125, -0.00625, 0.003125, -0.0015625]
        ),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=1.0,
        summation_terminal_degree=400,
    )
    result = evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        contour_fraction=0.25,
    )

    assert result.low_high_coupling_norm_upper == pytest.approx(
        isolation.cross_block_operator_norm
        + isolation.total_potential_uncertainty
    )
    assert result.high_block_spectral_upper == pytest.approx(
        isolation.high_block_upper_bound
        + isolation.total_potential_uncertainty
    )
    assert result.full_resolvent_norm_upper == pytest.approx(
        1.0
        / min(
            result.contour_radius,
            isolation.conditional_exact_gap_lower_bound
            - result.contour_radius,
        )
    )
    assert result.high_row_resolvent_norm_upper > (
        1.0 / result.high_block_margin_lower
    )
    assert result.closed


def test_high_resolvent_propagates_to_operator_ball() -> None:
    isolation = _zero_field_isolation()
    radius = 0.01
    source = evaluate_chapter6_wlc_high_resolvent_bound(isolation)
    ball = evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        operator_ball_radius=radius,
    )

    assert ball.operator_ball_radius == radius
    assert ball.uniform_gap_lower == pytest.approx(
        source.uniform_gap_lower - 2.0 * radius
    )
    assert ball.principal_eigenvalue_lower == pytest.approx(
        source.principal_eigenvalue_lower - radius
    )
    assert ball.high_block_spectral_upper == pytest.approx(
        source.high_block_spectral_upper + radius
    )
    assert ball.low_high_coupling_norm_upper == pytest.approx(
        source.low_high_coupling_norm_upper + radius
    )
    assert ball.high_row_resolvent_norm_upper > (
        source.high_row_resolvent_norm_upper
    )
    assert ball.operator_ball_enclosed
    assert ball.closed


def test_high_resolvent_diffusion_floor_grows_quadratically() -> None:
    low = _zero_field_isolation()
    high = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=40,
        field_coefficients=np.zeros(20),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )
    low_bound = evaluate_chapter6_wlc_high_resolvent_bound(low)
    high_bound = evaluate_chapter6_wlc_high_resolvent_bound(high)

    expected_ratio = (42.0 * 43.0) / (22.0 * 23.0)
    assert high_bound.diffusion_floor / low_bound.diffusion_floor == pytest.approx(
        expected_ratio
    )
    assert (
        high_bound.high_row_resolvent_norm_upper
        < low_bound.high_row_resolvent_norm_upper
    )


def test_high_resolvent_encloses_extended_finite_generator() -> None:
    maximum = 12
    field = np.array(
        [0.05, -0.025, 0.0125, -0.00625, 0.003125, -0.0015625]
    )
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=maximum,
        field_coefficients=field,
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=1.0,
        summation_terminal_degree=400,
    )
    bound = evaluate_chapter6_wlc_high_resolvent_bound(isolation)
    extended_field = np.zeros(maximum)
    extended_field[: len(field)] = field
    _, generator = _axisymmetric_generator(
        2 * maximum,
        extended_field,
        10.0,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    principal = float(eigenvalues[-1])
    low_dimension = maximum // 2 + 1
    identity = np.eye(len(generator))
    observed_high_row = 0.0
    for angle in np.linspace(0.0, 2.0 * math.pi, 129)[:-1]:
        z = principal + bound.contour_radius * np.exp(1j * angle)
        resolvent = np.linalg.inv(z * identity - generator)
        observed_high_row = max(
            observed_high_row,
            float(np.linalg.norm(resolvent[low_dimension:, :], ord=2)),
        )
    high_projector_row = float(
        np.linalg.norm(eigenvectors[low_dimension:, -1])
    )

    assert observed_high_row <= bound.high_row_resolvent_norm_upper
    assert high_projector_row <= bound.high_projector_row_norm_upper


def test_nested_high_resolvent_keeps_known_source_modes_exact() -> None:
    source = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )
    result = evaluate_chapter6_wlc_nested_high_resolvent_bound(
        source,
        low_maximum_degree=6,
        field_coefficients=np.zeros(10),
        tail_split_degree=40,
        operator_ball_radius=0.01,
    )

    uncertainty = source.total_potential_uncertainty
    assert result.maximum_degree == 6
    assert result.next_even_degree == 8
    assert result.diffusion_floor == pytest.approx(3.6)
    assert result.exact_gap_lower == source.conditional_exact_gap_lower_bound
    assert result.uniform_gap_lower == pytest.approx(
        source.conditional_exact_gap_lower_bound - 0.02
    )
    assert result.high_block_spectral_upper == pytest.approx(
        -3.6 + uncertainty + 0.01
    )
    assert result.low_high_coupling_norm_upper == pytest.approx(
        uncertainty + 0.01
    )
    assert result.diffusion_dominated
    assert result.operator_ball_enclosed
    assert result.closed


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_arb_symmetric_spectral_upper_encloses_binary64_matrix() -> None:
    matrix = np.array(
        [
            [0.25, -0.125, 0.0625],
            [-0.125, -1.0, 0.2],
            [0.0625, 0.2, -2.0],
        ]
    )

    certificate = evaluate_chapter6_arb_symmetric_spectral_upper(matrix)

    assert certificate.dimension == 3
    assert certificate.precision_bits == 128
    assert certificate.eigenvalue_count == 3
    assert certificate.maximum_eigenvalue_upper_bound >= np.linalg.eigvalsh(
        matrix
    )[-1]
    assert certificate.maximum_eigenvalue_upper_bound < 0.27
    assert certificate.binary64_inputs_enclosed
    assert certificate.every_eigenvalue_enclosed
    assert certificate.closed


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_arb_symmetric_spectral_upper_accepts_repeated_eigenvalues() -> None:
    matrix = np.diag([0.5, 0.05, 0.05, 0.0])

    certificate = evaluate_chapter6_arb_symmetric_spectral_upper(matrix)

    assert certificate.eigenvalue_count == 4
    assert certificate.maximum_eigenvalue_upper_bound >= 0.5
    assert certificate.maximum_eigenvalue_upper_bound < 0.500000000001
    assert certificate.every_eigenvalue_enclosed
    assert certificate.closed


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_arb_symmetric_top_two_enclosure_orders_separated_eigenvalues() -> None:
    matrix = np.diag([1.25, -0.5, -3.0])

    certificate = evaluate_chapter6_arb_symmetric_top_two_enclosure(matrix)

    assert certificate.dimension == 3
    assert certificate.principal_eigenvalue_lower_bound <= 1.25
    assert certificate.principal_eigenvalue_upper_bound >= 1.25
    assert certificate.second_eigenvalue_upper_bound >= -0.5
    assert certificate.second_eigenvalue_upper_bound < 1.25
    assert certificate.principal_separation_lower_bound > 1.7
    assert certificate.every_eigenvalue_enclosed
    assert certificate.principal_eigenvalue_isolated
    assert certificate.closed


def test_arb_symmetric_spectral_upper_rejects_asymmetric_matrix() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        evaluate_chapter6_arb_symmetric_spectral_upper(
            np.array([[1.0, 0.25], [0.25000000000000006, 0.0]])
        )


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_sharp_source_gap_charges_tail_coupling_quadratically() -> None:
    source = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )

    result = evaluate_chapter6_wlc_sharp_source_gap(
        source,
        field_coefficients=np.zeros(10),
        tail_split_degree=40,
        operator_ball_radius=0.01,
    )

    assert result.finite_principal_eigenvalue_lower_bound == pytest.approx(0.0)
    assert result.finite_second_eigenvalue_upper_bound == pytest.approx(-0.3)
    assert 0.0 <= result.finite_tail_cross_norm_upper < 1e-9
    assert result.known_source_second_eigenvalue_upper_bound == pytest.approx(
        -0.3
    )
    assert result.known_source_gap_lower_bound == pytest.approx(0.3)
    assert result.exact_source_gap_lower_bound == pytest.approx(
        0.3 - 2.0 * source.total_potential_uncertainty
    )
    assert result.uniform_ball_gap_lower_bound == pytest.approx(
        result.exact_source_gap_lower_bound - 0.02
    )
    assert result.finite_spectrum_certified
    assert result.tail_block_enclosed
    assert result.closed


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_nested_high_resolvent_accepts_arb_finite_spectrum() -> None:
    source = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )

    result = evaluate_chapter6_wlc_nested_high_resolvent_bound(
        source,
        low_maximum_degree=6,
        field_coefficients=np.zeros(10),
        tail_split_degree=40,
        operator_ball_radius=0.01,
        finite_high_spectral_method="arb",
    )

    assert result.finite_high_spectral_method == "arb"
    assert result.finite_high_spectral_upper_certified
    assert result.closed


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_nested_high_resolvent_consumes_matching_sharp_source_gap() -> None:
    field = np.zeros(10)
    field[0] = 0.1
    source = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=field,
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.8,
        summation_terminal_degree=400,
    )
    radius = 0.01
    sharp = evaluate_chapter6_wlc_sharp_source_gap(
        source,
        field_coefficients=field,
        tail_split_degree=40,
        operator_ball_radius=radius,
    )
    baseline = evaluate_chapter6_wlc_nested_high_resolvent_bound(
        source,
        low_maximum_degree=6,
        field_coefficients=field,
        tail_split_degree=40,
        operator_ball_radius=radius,
    )
    sharpened = evaluate_chapter6_wlc_nested_high_resolvent_bound(
        source,
        low_maximum_degree=6,
        field_coefficients=field,
        tail_split_degree=40,
        operator_ball_radius=radius,
        sharp_source_gap=sharp,
    )

    assert sharpened.exact_gap_lower == pytest.approx(
        sharp.exact_source_gap_lower_bound
    )
    assert sharpened.uniform_gap_lower == pytest.approx(
        sharp.uniform_ball_gap_lower_bound
    )
    assert sharpened.exact_gap_lower > baseline.exact_gap_lower
    assert sharpened.high_row_resolvent_norm_upper < (
        baseline.high_row_resolvent_norm_upper
    )
    assert sharpened.sharp_source_gap_consumed
    assert sharpened.closed


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for the Arb spectral certificate",
)
def test_nested_high_resolvent_rejects_mismatched_sharp_gap_ball() -> None:
    source = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )
    sharp = evaluate_chapter6_wlc_sharp_source_gap(
        source,
        field_coefficients=np.zeros(10),
        tail_split_degree=40,
        operator_ball_radius=0.01,
    )

    with pytest.raises(ValueError, match="does not match"):
        evaluate_chapter6_wlc_nested_high_resolvent_bound(
            source,
            low_maximum_degree=6,
            field_coefficients=np.zeros(10),
            tail_split_degree=40,
            operator_ball_radius=0.02,
            sharp_source_gap=sharp,
        )


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"low_maximum_degree": 20}, ValueError),
        ({"field_coefficients": np.zeros(9)}, ValueError),
        ({"tail_split_degree": 24}, ValueError),
        ({"tail_split_degree": 41}, ValueError),
        ({"finite_high_spectral_method": "numpy"}, ValueError),
    ],
)
def test_nested_high_resolvent_rejects_invalid_split(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    source = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )
    arguments: dict[str, object] = {
        "source_isolation": source,
        "low_maximum_degree": 6,
        "field_coefficients": np.zeros(10),
        "tail_split_degree": 40,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_wlc_nested_high_resolvent_bound(**arguments)


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"isolation": object()}, TypeError),
        ({"contour_fraction": True}, TypeError),
        ({"contour_fraction": 0.0}, ValueError),
        ({"contour_fraction": 0.51}, ValueError),
        ({"operator_ball_radius": False}, TypeError),
        ({"operator_ball_radius": -0.01}, ValueError),
    ],
)
def test_high_resolvent_rejects_invalid_inputs(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "isolation": _zero_field_isolation(),
        "contour_fraction": 0.5,
        "operator_ball_radius": 0.0,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_wlc_high_resolvent_bound(**arguments)


def test_high_resolvent_rejects_open_isolation_and_exhausted_margin() -> None:
    isolation = _zero_field_isolation()
    with pytest.raises(ValueError, match="closed"):
        evaluate_chapter6_wlc_high_resolvent_bound(
            replace(isolation, closed=False)
        )

    exhausted = replace(
        isolation,
        high_block_upper_bound=math.nextafter(
            isolation.projected_top_eigenvalue,
            -math.inf,
        ),
    )
    with pytest.raises(ValueError, match="high-block margin"):
        evaluate_chapter6_wlc_high_resolvent_bound(exhausted)

    with pytest.raises(ValueError, match="spectral gap"):
        evaluate_chapter6_wlc_high_resolvent_bound(
            isolation,
            operator_ball_radius=(
                0.5 * isolation.conditional_exact_gap_lower_bound
            ),
        )
