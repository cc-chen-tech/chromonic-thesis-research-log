from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

import chromonic.chapter5_wlc_source_resolvent_homotopy as homotopy_module
from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    evaluate_chapter5_wlc_source_resolvent_vector,
)
from chromonic.chapter5_wlc_source_resolvent_homotopy import (
    evaluate_chapter5_wlc_source_resolvent_response,
    integrate_chapter5_wlc_source_resolvent_homotopy,
)


def _matrix_pair():
    seed = np.array(
        [
            [1.0, 0.3, -0.2, 0.1],
            [0.3, -0.7, 0.25, -0.15],
            [-0.2, 0.25, 0.4, 0.2],
            [0.1, -0.15, 0.2, 1.4],
        ]
    )
    generator = 0.5 * (seed + seed.T)
    direction_seed = np.array(
        [
            [0.2, -0.1, 0.05, 0.03],
            [-0.1, 0.4, 0.08, -0.02],
            [0.05, 0.08, -0.3, 0.07],
            [0.03, -0.02, 0.07, 0.1],
        ]
    )
    direction = 0.5 * (direction_seed + direction_seed.T)
    return generator, direction


def test_source_resolvent_response_matches_direct_vector_and_component_sum():
    generator, direction = _matrix_pair()
    result = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    direct = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues,
        eigenvectors,
    )

    assert np.allclose(result.source_vector, direct.vector, atol=2e-14)
    assert np.allclose(
        result.source_vector_derivative,
        result.gap_component
        + result.overlap_component
        + result.deformation_component,
        atol=result.identity_budget,
    )
    assert result.status == "closed"


def test_source_resolvent_response_matches_centered_finite_difference():
    generator, direction = _matrix_pair()
    result = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    errors = []
    for step in (1.0e-3, 5.0e-4, 2.5e-4):
        endpoint_vectors = []
        for sign in (-1.0, 1.0):
            eigenvalues, eigenvectors = np.linalg.eigh(
                generator + sign * step * direction
            )
            endpoint_vectors.append(
                evaluate_chapter5_wlc_source_resolvent_vector(
                    eigenvalues,
                    eigenvectors,
                ).vector
            )
        finite_difference = (
            endpoint_vectors[1] - endpoint_vectors[0]
        ) / (2.0 * step)
        errors.append(
            np.linalg.norm(finite_difference - result.source_vector_derivative)
        )

    assert errors[0] > 3.5 * errors[1]
    assert errors[1] > 3.5 * errors[2]
    assert errors[-1] < 4.0e-7


def test_source_resolvent_response_is_affine_scale_invariant():
    generator, direction = _matrix_pair()
    baseline = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    transformed = evaluate_chapter5_wlc_source_resolvent_response(
        7.0 * generator + 13.0 * np.eye(len(generator)),
        7.0 * direction,
    )

    for field in (
        "source_vector",
        "source_vector_derivative",
        "gap_component",
        "overlap_component",
        "deformation_component",
    ):
        assert np.allclose(getattr(transformed, field), getattr(baseline, field), atol=2e-13)


def test_source_resolvent_response_is_frozen_and_evidence_recomputes():
    generator, direction = _matrix_pair()
    result = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)

    with pytest.raises(FrozenInstanceError):
        result.dominant_gap = 1.0
    assert not result.source_vector.flags.writeable
    with pytest.raises(ValueError):
        result.source_vector[0] = 0.0
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_response_evidence_status(
            result
        )
        == "closed"
    )
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_response_evidence_status(
            replace(
                result,
                deformation_component=2.0 * result.deformation_component,
            )
        )
        == "derived_identity_not_closed"
    )


def test_source_resolvent_response_rejects_malformed_matrices():
    generator, direction = _matrix_pair()
    with pytest.raises(ValueError, match="symmetric"):
        evaluate_chapter5_wlc_source_resolvent_response(
            generator,
            direction + np.triu(np.ones_like(direction), 1),
        )
    with pytest.raises(ValueError, match="three states"):
        evaluate_chapter5_wlc_source_resolvent_response(
            generator[:2, :2],
            direction[:2, :2],
        )


def test_source_resolvent_homotopy_reconstructs_endpoint_difference():
    harmonic, direction = _matrix_pair()
    nonlinear = harmonic + 0.8 * direction
    result = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        nonlinear,
    )
    endpoint_difference = result.nonlinear_vector - result.harmonic_vector
    reconstructed = (
        result.gap_integral
        + result.overlap_integral
        + result.deformation_integral
    )

    assert np.linalg.norm(endpoint_difference - reconstructed) <= (
        result.reconstruction_tolerance
    )
    assert (
        result.gap_projection
        + result.overlap_projection
        + result.deformation_projection
    ) == pytest.approx(1.0, abs=result.reconstruction_tolerance)
    assert result.lower_order == 24
    assert result.upper_order == 48
    assert result.status == "closed"


def test_source_resolvent_homotopy_is_affine_scale_invariant():
    harmonic, direction = _matrix_pair()
    nonlinear = harmonic + 0.8 * direction
    baseline = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        nonlinear,
    )
    transformed = integrate_chapter5_wlc_source_resolvent_homotopy(
        5.0 * harmonic + 9.0 * np.eye(len(harmonic)),
        5.0 * nonlinear + 9.0 * np.eye(len(harmonic)),
    )

    for field in (
        "endpoint_difference",
        "gap_integral",
        "overlap_integral",
        "deformation_integral",
    ):
        assert np.allclose(getattr(transformed, field), getattr(baseline, field), atol=3e-12)


def test_source_resolvent_homotopy_evidence_recomputes_path():
    harmonic, direction = _matrix_pair()
    result = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        harmonic + 0.8 * direction,
    )

    assert not result.deformation_integral.flags.writeable
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_homotopy_evidence_status(
            result
        )
        == "closed"
    )
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_homotopy_evidence_status(
            replace(
                result,
                deformation_projection=0.5 * result.deformation_projection,
            )
        )
        == "derived_identity_not_closed"
    )
