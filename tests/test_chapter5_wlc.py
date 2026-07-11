import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.odf import (
    integrate,
    onsager_kernel_matrix,
    onsager_legendre_eigenvalue,
)


def test_even_legendre_wlc_basis_is_orthonormal_and_even():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    gram = (basis.basis_values * basis.grid.weights) @ basis.basis_values.T

    assert basis.degrees.tolist() == [0, 2, 4, 6, 8]
    assert np.allclose(gram, np.eye(5), rtol=0.0, atol=2e-13)
    assert np.allclose(basis.basis_values[0], 1.0)


def test_wlc_gaunt_tensor_matches_direct_triple_products():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)

    assert np.allclose(
        basis.gaunt_tensors,
        basis.gaunt_tensors.swapaxes(1, 2),
    )
    assert np.allclose(basis.gaunt_tensors[0], np.eye(5), atol=2e-13)
    for k, i, j in [(1, 1, 0), (2, 1, 1), (3, 2, 1), (4, 4, 4)]:
        direct = integrate(
            basis.grid,
            basis.basis_values[k]
            * basis.basis_values[i]
            * basis.basis_values[j],
        )
        assert basis.gaunt_tensors[k, i, j] == pytest.approx(
            direct,
            abs=2e-13,
        )


def test_analytic_onsager_modes_match_direct_kernel_action():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=96)
    kernel = onsager_kernel_matrix(basis.grid, azimuth_points=384)
    for index, degree in enumerate(basis.degrees):
        field = kernel @ basis.basis_values[index]
        projected = integrate(
            basis.grid,
            basis.basis_values[index] * field,
        )
        assert basis.onsager_eigenvalues[index] == pytest.approx(
            onsager_legendre_eigenvalue(int(degree)),
            abs=1e-15,
        )
        assert projected == pytest.approx(
            basis.onsager_eigenvalues[index],
            rel=2e-3,
            abs=2e-5,
        )
