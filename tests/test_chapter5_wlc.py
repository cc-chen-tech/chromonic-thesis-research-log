import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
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


def test_zero_field_wlc_propagator_has_unit_partition_and_uniform_segments():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    lengths = np.array([1.0, 3.0, 10.0, 80.0])
    state = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.zeros(4),
        persistence_length=5.0,
    )

    assert np.allclose(state.log_partition_factors, 0.0, atol=2e-14)
    assert np.allclose(
        state.segment_odf_coefficients[:, 0],
        1.0,
        atol=2e-13,
    )
    assert np.allclose(
        state.segment_odf_coefficients[:, 1:],
        0.0,
        atol=2e-13,
    )
    assert state.dominant_eigenvalue == pytest.approx(0.0, abs=2e-14)


def test_frechet_segment_modes_equal_partition_derivatives():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=80)
    lengths = np.array([1.0, 2.0, 7.0, 30.0])
    field = np.array([-1.1, 0.18, -0.04, 0.01])
    state = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=field,
        persistence_length=6.0,
    )

    for mode in range(len(field)):
        step = 2e-6 * max(1.0, abs(field[mode]))
        plus_field = field.copy()
        minus_field = field.copy()
        plus_field[mode] += step
        minus_field[mode] -= step
        plus = evaluate_chapter5_wlc_propagator(
            basis,
            lengths,
            plus_field,
            6.0,
        )
        minus = evaluate_chapter5_wlc_propagator(
            basis,
            lengths,
            minus_field,
            6.0,
        )
        derivative = (
            plus.log_partition_factors - minus.log_partition_factors
        ) / (2.0 * step)
        expected = (
            -lengths * state.segment_odf_coefficients[:, mode + 1]
        )
        assert np.allclose(
            derivative,
            expected,
            rtol=2e-6,
            atol=2e-8,
        )


def test_long_contour_partition_slope_is_dominant_eigenvalue():
    basis = even_legendre_wlc_basis(maximum_degree=10, quadrature_points=80)
    state = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([200.0, 400.0]),
        field_coefficients=np.array([-1.2, 0.2, -0.05, 0.01, -0.002]),
        persistence_length=8.0,
    )
    slope = (
        state.log_partition_factors[1]
        - state.log_partition_factors[0]
    ) / 200.0

    assert slope == pytest.approx(state.dominant_eigenvalue, rel=2e-8)


def test_wlc_propagator_approaches_rigid_orientation_integrals():
    basis = even_legendre_wlc_basis(maximum_degree=20, quadrature_points=160)
    lengths = np.array([1.0, 2.0, 4.0])
    field = np.zeros(10)
    field[0] = -1.0
    field[1] = 0.12
    state = evaluate_chapter5_wlc_propagator(
        basis,
        lengths,
        field,
        persistence_length=1e9,
    )
    potential = field @ basis.basis_values[1:]

    for row, length in enumerate(lengths):
        weights = np.exp(-length * potential)
        partition = integrate(basis.grid, weights)
        distribution = weights / partition
        direct_modes = (
            basis.basis_values * basis.grid.weights
        ) @ distribution
        assert state.log_partition_factors[row] == pytest.approx(
            np.log(partition),
            rel=2e-5,
            abs=2e-7,
        )
        assert np.allclose(
            state.segment_odf_coefficients[row, :8],
            direct_modes[:8],
            rtol=2e-4,
            atol=2e-5,
        )
