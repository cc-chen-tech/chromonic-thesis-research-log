import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    chapter6_real_apolar_wlc_basis,
)
from chromonic.odf import onsager_legendre_eigenvalue


def test_real_apolar_wlc_basis_closes_normalization_and_known_y22():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    assert basis.mode_degrees.tolist() == [0] + [2] * 5 + [4] * 9
    assert basis.mode_orders.tolist() == (
        [0] + list(range(-2, 3)) + list(range(-4, 5))
    )
    assert np.max(
        np.abs(basis.gram_matrix - np.eye(len(basis.mode_degrees)))
    ) < 2e-12
    assert np.max(
        np.abs(
            basis.basis_values[:, sphere.antipodal_indices]
            - basis.basis_values
        )
    ) < 2e-12
    assert np.max(np.abs(basis.basis_values[0] - 1.0)) < 2e-14

    y22_index = int(
        np.flatnonzero(
            (basis.mode_degrees == 2) & (basis.mode_orders == 2)
        )[0]
    )
    x, y, _ = sphere.directions.T
    expected_y22 = 0.5 * np.sqrt(15.0) * (x**2 - y**2)
    assert np.max(
        np.abs(basis.basis_values[y22_index] - expected_y22)
    ) < 2e-13


def test_real_apolar_wlc_gaunt_and_onsager_spectra_have_full_degeneracy():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    assert np.max(
        np.abs(basis.gaunt_tensors[0] - np.eye(len(basis.mode_degrees)))
    ) < 2e-12
    direct = np.einsum(
        "x,ax,bx,cx->abc",
        sphere.weights,
        basis.basis_values,
        basis.basis_values,
        basis.basis_values,
        optimize=True,
    )
    assert np.max(np.abs(basis.gaunt_tensors - direct)) < 3e-13
    for degree in (0, 2, 4):
        selected = basis.mode_degrees == degree
        assert np.count_nonzero(selected) == 2 * degree + 1
        assert np.all(
            basis.onsager_eigenvalues[selected]
            == pytest.approx(onsager_legendre_eigenvalue(degree))
        )


@pytest.mark.parametrize(
    ("maximum_degree", "polar_points", "azimuth_points", "message"),
    [
        (-2, 20, 48, "maximum_degree"),
        (3, 20, 48, "maximum_degree"),
        (8, 4, 8, "underresolved"),
    ],
)
def test_real_apolar_wlc_basis_rejects_invalid_or_underresolved_controls(
    maximum_degree,
    polar_points,
    azimuth_points,
    message,
):
    sphere = chapter6_full_sphere_quadrature(polar_points, azimuth_points)
    with pytest.raises((TypeError, ValueError), match=message):
        chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
