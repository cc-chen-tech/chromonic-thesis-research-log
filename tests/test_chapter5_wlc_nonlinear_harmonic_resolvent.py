from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_harmonic_galerkin_resolvent import (
    evaluate_chapter5_wlc_harmonic_galerkin_resolvent,
)
from chromonic.chapter5_wlc_infinite import evaluate_chapter5_wlc_spectral_population
from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    compare_chapter5_wlc_nonlinear_harmonic_resolvent,
    evaluate_chapter5_wlc_source_resolvent_vector,
)
from chromonic.chapter5_wlc_population_resolvent import (
    evaluate_chapter5_wlc_population_resolvent_bound,
)


def _eigensystem():
    eigenvalues = np.array([-5.0, -2.0, -0.5])
    seed = np.array(
        [[1.0, 2.0, 3.0], [2.0, -1.0, 1.0], [1.0, 1.0, -1.0]]
    )
    eigenvectors, _ = np.linalg.qr(seed)
    return eigenvalues, eigenvectors


def test_source_resolvent_vector_matches_direct_eigenpair_sum():
    eigenvalues, eigenvectors = _eigensystem()
    result = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues,
        eigenvectors,
    )
    dominant = len(eigenvalues) - 1
    projections = eigenvectors[0]
    gaps = eigenvalues[dominant] - eigenvalues[:dominant]
    direct = eigenvectors[:, :dominant] @ (
        gaps[-1]
        * projections[:dominant]
        / (abs(projections[dominant]) * gaps)
    )

    assert np.allclose(result.vector, direct, atol=2e-15)
    assert result.vector_norm_squared == pytest.approx(np.dot(direct, direct), rel=2e-15)
    assert result.vector_norm_squared == pytest.approx(
        result.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert result.status == "closed"


def test_source_resolvent_vector_is_sign_and_scalar_shift_invariant():
    eigenvalues, eigenvectors = _eigensystem()
    baseline = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues,
        eigenvectors,
    )
    signs = np.array([-1.0, 1.0, -1.0])
    changed = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues + 17.0,
        eigenvectors * signs[None, :],
    )

    assert np.allclose(changed.vector, baseline.vector, atol=2e-15)
    assert changed.reduced_resolvent_constant == pytest.approx(
        baseline.reduced_resolvent_constant,
        rel=2e-15,
    )


def test_real_finite_pair_closes_vector_gap_identity():
    basis = even_legendre_wlc_basis(12, 160)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.2, 0.11, -0.025, 0.006, -0.001, 0.0002]),
        persistence_length=30.0,
    )
    lambda_effective = propagator.dominant_eigenvalue + 0.2
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    nonlinear = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    harmonic = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        18.0,
        12,
        160,
    )
    result = compare_chapter5_wlc_nonlinear_harmonic_resolvent(
        propagator,
        nonlinear,
        harmonic,
        matched_localization_parameter=18.0,
    )

    expected_gap_squared = (
        result.nonlinear_kappa
        + result.harmonic_kappa
        - 2.0
        * np.sqrt(result.nonlinear_kappa * result.harmonic_kappa)
        * result.vector_cosine
    )
    assert result.vector_gap**2 == pytest.approx(expected_gap_squared, abs=2e-14)
    assert result.relative_vector_gap == pytest.approx(
        result.vector_gap / np.sqrt(result.nonlinear_kappa),
        rel=2e-15,
    )
    assert result.nonlinear_kappa == pytest.approx(
        nonlinear.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert result.harmonic_kappa == pytest.approx(
        harmonic.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert result.status == "closed"


def test_source_resolvent_result_is_frozen_and_vector_read_only():
    result = evaluate_chapter5_wlc_source_resolvent_vector(*_eigensystem())

    with pytest.raises(FrozenInstanceError):
        result.top_two_spacing = 1.0
    assert not result.vector.flags.writeable
    with pytest.raises(ValueError):
        result.vector[0] = 0.0


def test_source_resolvent_rejects_nonfinite_and_nonorthogonal_eigensystems():
    eigenvalues, eigenvectors = _eigensystem()
    with pytest.raises(ValueError, match="finite"):
        evaluate_chapter5_wlc_source_resolvent_vector(
            np.array([eigenvalues[0], np.nan, eigenvalues[2]]),
            eigenvectors,
        )
    with pytest.raises(ValueError, match="orthonormal"):
        evaluate_chapter5_wlc_source_resolvent_vector(
            eigenvalues,
            1.01 * eigenvectors,
        )


def test_pair_rejects_relabelled_matched_localization():
    basis = even_legendre_wlc_basis(8, 96)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.0, 0.08, -0.01, 0.002]),
        persistence_length=10.0,
    )
    lambda_effective = propagator.dominant_eigenvalue + 0.5
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    nonlinear = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    harmonic = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(10.0, 8, 96)

    with pytest.raises(ValueError, match="does not match"):
        compare_chapter5_wlc_nonlinear_harmonic_resolvent(
            propagator,
            nonlinear,
            harmonic,
            matched_localization_parameter=11.0,
        )
