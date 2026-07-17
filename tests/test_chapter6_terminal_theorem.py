from dataclasses import replace

import numpy as np
import pytest

from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
    evaluate_chapter6_onsager_terminal_spectrum,
    evaluate_chapter6_terminal_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_terminal_curvature,
)
from chromonic.odf import onsager_legendre_eigenvalue


@pytest.fixture(scope="module")
def degree_four_terminal():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[0]
    _, source, _ = raw_checker._solve_authoritative_source(config)
    return evaluate_chapter6_spherical_wlc_terminal_curvature(
        source,
        perturbation_size=2e-4,
    )


def test_closed_form_spectrum_matches_existing_onsager_normalization():
    for degree in range(2, 22, 2):
        assert chapter6_onsager_even_eigenvalue_closed_form(
            degree
        ) == pytest.approx(
            onsager_legendre_eigenvalue(degree),
            rel=1e-7,
            abs=1e-11,
        )


def test_terminal_spectrum_satisfies_exact_recurrence():
    result = evaluate_chapter6_onsager_terminal_spectrum(20)

    assert np.array_equal(result.degrees, np.arange(2, 22, 2))
    assert np.isnan(result.recurrence_ratios[0])
    for index, degree in enumerate(result.degrees[1:], start=1):
        n = int(degree) // 2
        expected = ((2 * n - 3) * (2 * n - 1)) / (4 * n * (n + 1))
        assert result.recurrence_ratios[index] == pytest.approx(
            expected,
            rel=0.0,
            abs=2e-14,
        )
    assert result.status == "chapter6_onsager_terminal_spectrum_evaluated"
    assert not result.degrees.flags.writeable
    assert not result.eigenvalues.flags.writeable
    assert not result.scaled_eigenvalues.flags.writeable


def test_scaled_terminal_spectrum_converges_monotonically_to_one():
    result = evaluate_chapter6_onsager_terminal_spectrum(
        maximum_degree=400,
        minimum_degree=20,
    )

    assert np.all(result.eigenvalues < 0.0)
    assert np.all(np.diff(result.scaled_eigenvalues) > 0.0)
    assert np.all(result.scaled_eigenvalues < 1.0)
    assert result.scaled_eigenvalues[-1] > 0.996
    assert result.maximum_asymptotic_error < 0.005


@pytest.mark.parametrize("degree", [True, 2.0, "2"])
def test_closed_form_spectrum_rejects_noninteger_degrees(degree):
    with pytest.raises(TypeError, match="integer"):
        chapter6_onsager_even_eigenvalue_closed_form(degree)


@pytest.mark.parametrize("degree", [-2, 0, 1, 3, 5])
def test_closed_form_spectrum_rejects_nonpositive_or_odd_degrees(degree):
    with pytest.raises(ValueError, match="positive and even"):
        chapter6_onsager_even_eigenvalue_closed_form(degree)


@pytest.mark.parametrize(
    ("maximum_degree", "minimum_degree"),
    [
        (True, 2),
        (4.0, 2),
        (0, 2),
        (3, 2),
        (4, 0),
        (4, 3),
        (2, 4),
    ],
)
def test_terminal_spectrum_rejects_invalid_intervals(
    maximum_degree,
    minimum_degree,
):
    error = TypeError if isinstance(maximum_degree, (bool, float)) else ValueError
    with pytest.raises(error):
        evaluate_chapter6_onsager_terminal_spectrum(
            maximum_degree=maximum_degree,
            minimum_degree=minimum_degree,
        )


def test_terminal_factorization_matches_authoritative_residual(
    degree_four_terminal,
):
    result = evaluate_chapter6_terminal_factorization(degree_four_terminal)

    assert np.allclose(
        result.predicted_residual_responses,
        degree_four_terminal.residual_responses,
        rtol=0.0,
        atol=2e-8,
    )
    assert np.allclose(
        result.predicted_raw_curvatures,
        degree_four_terminal.raw_curvatures,
        rtol=0.0,
        atol=2e-8,
    )
    assert np.allclose(
        result.predicted_density_ratios,
        degree_four_terminal.density_ratios,
        rtol=0.0,
        atol=2e-8,
    )
    assert result.maximum_degree == 4
    assert result.onsager_eigenvalue == pytest.approx(-np.pi / 256.0)
    assert result.maximum_factorization_error < 2e-8
    assert result.closed
    assert result.status == "chapter6_terminal_factorization_closed"
    assert not result.predicted_residual_responses.flags.writeable
    assert not result.predicted_raw_curvatures.flags.writeable


def test_terminal_factorization_fails_closed_on_inconsistent_observation(
    degree_four_terminal,
):
    inconsistent = replace(
        degree_four_terminal,
        residual_responses=degree_four_terminal.residual_responses + 0.01,
    )

    result = evaluate_chapter6_terminal_factorization(inconsistent)

    assert result.maximum_factorization_error >= 0.01 - 1e-12
    assert not result.closed
    assert result.status == "chapter6_terminal_factorization_not_closed"


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.nan, np.inf])
def test_terminal_factorization_rejects_invalid_tolerance(
    degree_four_terminal,
    tolerance,
):
    with pytest.raises(ValueError, match="tolerance"):
        evaluate_chapter6_terminal_factorization(
            degree_four_terminal,
            factorization_tolerance=tolerance,
        )


def test_terminal_factorization_rejects_invalid_terminal_inputs(
    degree_four_terminal,
):
    with pytest.raises(TypeError, match="terminal"):
        evaluate_chapter6_terminal_factorization(object())

    with pytest.raises(ValueError, match="greater than two"):
        evaluate_chapter6_terminal_factorization(
            replace(degree_four_terminal, maximum_degree=2)
        )

    bad_density_state = replace(
        degree_four_terminal.source.state,
        target_molecular_density=np.nan,
    )
    bad_density_source = replace(
        degree_four_terminal.source,
        state=bad_density_state,
    )
    with pytest.raises(ValueError, match="density"):
        evaluate_chapter6_terminal_factorization(
            replace(degree_four_terminal, source=bad_density_source)
        )

    bad_geometry = replace(
        degree_four_terminal.source.state.geometry,
        angular_excluded_scale=np.nan,
    )
    bad_geometry_state = replace(
        degree_four_terminal.source.state,
        geometry=bad_geometry,
    )
    bad_geometry_source = replace(
        degree_four_terminal.source,
        state=bad_geometry_state,
    )
    with pytest.raises(ValueError, match="excluded scale"):
        evaluate_chapter6_terminal_factorization(
            replace(degree_four_terminal, source=bad_geometry_source)
        )
