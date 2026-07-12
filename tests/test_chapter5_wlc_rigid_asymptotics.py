import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    chapter5_wlc_pole_field_geometry,
    evaluate_chapter5_wlc_harmonic_localization,
)


def test_modal_pole_geometry_matches_direct_angular_difference():
    basis = even_legendre_wlc_basis(12, 192)
    field = np.array([-1.1, 0.14, -0.025, 0.004, -0.0007, 0.0001])
    geometry = chapter5_wlc_pole_field_geometry(basis, field)
    theta = 2e-4
    mu = np.cos(theta)
    field_at_pole = float(
        np.dot(field, np.sqrt(2.0 * basis.degrees[1:] + 1.0))
    )
    legendre_values = np.array(
        [
            np.polynomial.legendre.legval(
                mu,
                np.eye(int(degree) + 1)[int(degree)],
            )
            for degree in basis.degrees[1:]
        ]
    )
    field_near_pole = float(
        np.dot(
            field,
            np.sqrt(2.0 * basis.degrees[1:] + 1.0) * legendre_values,
        )
    )
    finite_difference_curvature = (
        2.0 * (field_near_pole - field_at_pole) / theta**2
    )

    assert geometry.minimum_field == pytest.approx(field_at_pole, abs=2e-13)
    assert geometry.pole_curvature == pytest.approx(
        finite_difference_curvature,
        rel=2e-6,
    )


def test_harmonic_gap_and_overlap_errors_decrease_with_persistence():
    basis = even_legendre_wlc_basis(80, 256)
    field = np.zeros(40)
    field[0] = -1.0
    gap_errors = []
    overlap_errors = []
    for persistence_length in (100.0, 1000.0, 10000.0):
        harmonic = evaluate_chapter5_wlc_harmonic_localization(
            basis=basis,
            field_coefficients=field,
            persistence_length=persistence_length,
        )
        exact = evaluate_chapter5_wlc_propagator(
            basis=basis,
            lengths=np.array([1.0]),
            field_coefficients=field,
            persistence_length=persistence_length,
        )
        exact_gap = -harmonic.pole_geometry.minimum_field - exact.dominant_eigenvalue
        exact_overlap = float(exact.eigenvectors[0, -1] ** 2)
        gap_errors.append(
            abs(exact_gap / harmonic.spectral_gap - 1.0)
        )
        overlap_errors.append(
            abs(exact_overlap / harmonic.dominant_overlap - 1.0)
        )

    assert np.all(np.diff(gap_errors) < 0.0)
    assert np.all(np.diff(overlap_errors) < 0.0)
    assert gap_errors[-1] < 0.03
    assert overlap_errors[-1] < 0.08
