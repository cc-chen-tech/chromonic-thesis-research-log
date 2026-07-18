from dataclasses import replace

import numpy as np
import pytest

from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)


@pytest.fixture(scope="module")
def degree_four_generalized():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[0]
    _, source, _ = raw_checker._solve_authoritative_source(config)
    raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    return evaluate_chapter6_spherical_wlc_generalized_stability(raw)


def test_fredholm_factorization_reconstructs_authoritative_hessian(
    degree_four_generalized,
):
    result = evaluate_chapter6_fredholm_factorization(
        degree_four_generalized
    )

    assert result.molecular_density == pytest.approx(2.2610436891)
    assert result.maximum_reconstruction_error < 2e-6
    assert result.operator_reconstruction_error < 2e-6
    assert np.max(result.goldstone_correction_residuals) < 2e-5
    assert np.allclose(
        result.compact_correction,
        result.compact_correction.T,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.min(result.correction_eigenvalues) == pytest.approx(
        -1.0,
        abs=2e-6,
    )
    assert result.finite_physical_ratio == pytest.approx(
        degree_four_generalized.minimum_physical_curvature
        / result.molecular_density
    )
    assert result.closed
    assert result.status == "chapter6_fredholm_factorization_closed"
    assert not result.susceptibility_half.flags.writeable
    assert not result.compact_correction.flags.writeable
    assert not result.predicted_whitened_hessian.flags.writeable


def test_fredholm_factorization_fails_closed_on_inconsistent_hessian(
    degree_four_generalized,
):
    dimension = len(degree_four_generalized.whitened_hessian)
    inconsistent = replace(
        degree_four_generalized,
        whitened_hessian=(
            degree_four_generalized.whitened_hessian
            + 0.01 * np.eye(dimension)
        ),
    )

    result = evaluate_chapter6_fredholm_factorization(inconsistent)

    assert result.maximum_reconstruction_error >= 0.009
    assert not result.closed
    assert result.status == "chapter6_fredholm_factorization_not_closed"


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.nan, np.inf])
def test_fredholm_factorization_rejects_invalid_tolerance(
    degree_four_generalized,
    tolerance,
):
    with pytest.raises(ValueError, match="tolerance"):
        evaluate_chapter6_fredholm_factorization(
            degree_four_generalized,
            factorization_tolerance=tolerance,
        )


def test_fredholm_factorization_rejects_invalid_sources(
    degree_four_generalized,
):
    with pytest.raises(TypeError, match="stability"):
        evaluate_chapter6_fredholm_factorization(object())

    bad_density_state = replace(
        degree_four_generalized.source.reduced_hessian.source.state,
        target_molecular_density=0.0,
    )
    bad_density_residual = replace(
        degree_four_generalized.source.reduced_hessian.source,
        state=bad_density_state,
    )
    bad_density_reduced = replace(
        degree_four_generalized.source.reduced_hessian,
        source=bad_density_residual,
    )
    bad_density_axisymmetric = replace(
        degree_four_generalized.source,
        reduced_hessian=bad_density_reduced,
    )
    with pytest.raises(ValueError, match="density"):
        evaluate_chapter6_fredholm_factorization(
            replace(
                degree_four_generalized,
                source=bad_density_axisymmetric,
            )
        )

    with pytest.raises(ValueError, match="dimensions"):
        evaluate_chapter6_fredholm_factorization(
            replace(
                degree_four_generalized,
                susceptibility_metric=(
                    degree_four_generalized.susceptibility_metric[:-1, :-1]
                ),
            )
        )

    bad_hessian = np.array(
        degree_four_generalized.whitened_hessian,
        copy=True,
    )
    bad_hessian[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_chapter6_fredholm_factorization(
            replace(
                degree_four_generalized,
                whitened_hessian=bad_hessian,
            )
        )
