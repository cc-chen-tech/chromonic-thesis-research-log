import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    chapter5_wlc_nematic_fraction,
    diagnose_chapter5_wlc_tail,
    evaluate_chapter5_wlc_free_energy,
    evaluate_chapter5_wlc_coexistence_point,
    evaluate_chapter5_wlc_phase_residual,
    evaluate_chapter5_wlc_propagator,
    even_legendre_gaunt_slice,
    even_legendre_wlc_basis,
    scan_chapter5_wlc_refinement,
    solve_chapter5_wlc_fixed_composition,
    solve_chapter5_wlc_coexistence,
    solve_chapter5_wlc_phase,
)
from chromonic.chapter5_annealed import (
    evaluate_chapter5_annealed_isotropic_state,
    solve_chapter5_annealed_phase_state,
)
from chromonic.odf import (
    integrate,
    legendre_p2,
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


def test_even_legendre_gaunt_slice_matches_full_basis_tensor():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=64)

    sliced = even_legendre_gaunt_slice(
        maximum_degree=12,
        direction_degree=10,
        quadrature_points=64,
    )

    assert sliced.shape == (7, 7)
    assert np.allclose(sliced, basis.gaunt_tensors[5], atol=2e-13)


def test_analytic_onsager_modes_match_direct_kernel_action():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=96)
    kernel = onsager_kernel_matrix(basis.grid, azimuth_points=384)
    for index, degree in enumerate(basis.degrees):
        field = np.einsum(
            "ij,j->i",
            kernel,
            basis.basis_values[index],
            optimize=False,
        )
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
    potential = np.einsum(
        "i,ij->j",
        field,
        basis.basis_values[1:],
        optimize=False,
    )

    for row, length in enumerate(lengths):
        weights = np.exp(-length * potential)
        partition = integrate(basis.grid, weights)
        distribution = weights / partition
        direct_modes = np.einsum(
            "ij,j->i",
            basis.basis_values * basis.grid.weights,
            distribution,
            optimize=False,
        )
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


def test_wlc_phase_residual_closes_on_exact_annealed_isotropic_state():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    isotropic = evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=0.8,
        length_cutoff=8,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    residual = evaluate_chapter5_wlc_phase_residual(
        basis=basis,
        lengths=np.arange(1, 9, dtype=float),
        molecular_density=0.8,
        field_coefficients=np.zeros(4),
        lambda_effective=-np.log(isotropic.geometric_ratio),
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        persistence_length=5.0,
    )

    assert residual.max_abs_residual < 2e-12
    assert np.allclose(
        residual.state.aggregate_densities,
        isotropic.functional.aggregate_densities,
        rtol=2e-12,
    )
    assert residual.physical_lambda == pytest.approx(
        isotropic.beta_lambda_1,
        abs=2e-12,
    )


def test_wlc_phase_solver_finds_ordered_rigid_monodisperse_state():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field_coefficients=np.array(
            [-1.6, 0.15, -0.03, 0.008, 0.0, 0.0]
        ),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        tolerance=1e-9,
        max_iterations=60,
        finite_difference_step=1e-5,
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-8
    assert root.result.state.total_order_parameter > 0.5
    assert root.status == "wlc_phase_converged"


def test_wlc_tail_is_exact_dominant_eigenvalue_exponent():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.arange(1, 5, dtype=float),
        molecular_density=4.0,
        initial_field_coefficients=np.array(
            [-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-9,
        max_iterations=60,
        finite_difference_step=1e-5,
    )
    tail = diagnose_chapter5_wlc_tail(root)
    expected = (
        -root.result.lambda_effective
        + root.result.state.propagator.dominant_eigenvalue
    )

    assert root.converged
    assert tail.tail_exponent == pytest.approx(expected, abs=1e-13)
    assert tail.normalizable == bool(expected < 0.0)
    assert tail.terminal_molecular_weight == pytest.approx(
        root.result.state.terminal_molecular_weight
    )


def test_wlc_pressure_is_legendre_transform_of_one_free_energy():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field_coefficients=np.array(
            [-1.6, 0.15, -0.03, 0.008, 0.0, 0.0]
        ),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        tolerance=1e-9,
        max_iterations=60,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        state=root.result.state,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )

    assert ledger.osmotic_pressure == pytest.approx(
        np.dot(
            root.result.state.aggregate_densities,
            ledger.aggregate_chemical_potentials,
        ) - ledger.free_energy_density,
        rel=2e-12,
    )


def test_wlc_chemical_potentials_are_reminimized_density_derivatives():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    lengths = np.array([1.0])
    densities = np.array([5.34])
    initial_field = np.array([-1.6, 0.15, -0.03, 0.008, 0.0, 0.0])
    composition = solve_chapter5_wlc_fixed_composition(
        basis=basis,
        lengths=lengths,
        aggregate_densities=densities,
        initial_field_coefficients=initial_field,
        persistence_length=1e8,
        excluded_volume_scale=1.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        composition.result.state,
        1.0,
        0.0,
        1.0,
    )
    step = 2e-5
    plus = solve_chapter5_wlc_fixed_composition(
        basis,
        lengths,
        densities + step,
        composition.result.state.field_coefficients,
        1e8,
        1.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    minus = solve_chapter5_wlc_fixed_composition(
        basis,
        lengths,
        densities - step,
        composition.result.state.field_coefficients,
        1e8,
        1.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    plus_f = evaluate_chapter5_wlc_free_energy(
        plus.result.state,
        1.0,
        0.0,
        1.0,
    )
    minus_f = evaluate_chapter5_wlc_free_energy(
        minus.result.state,
        1.0,
        0.0,
        1.0,
    )
    numerical = (
        plus_f.free_energy_density - minus_f.free_energy_density
    ) / (2.0 * step)

    assert composition.converged
    assert plus.converged and minus.converged
    assert numerical == pytest.approx(
        ledger.aggregate_chemical_potentials[0],
        rel=3e-4,
    )


def test_wlc_free_energy_recovers_exact_annealed_isotropic_ledger():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=0.8,
        length_cutoff=8,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        azimuth_points=192,
    )
    residual = evaluate_chapter5_wlc_phase_residual(
        basis=basis,
        lengths=np.arange(1, 9, dtype=float),
        molecular_density=0.8,
        field_coefficients=np.zeros(6),
        lambda_effective=-np.log(reference.geometric_ratio),
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        persistence_length=5.0,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        residual.state,
        1.0,
        0.7,
        0.2,
    )

    assert ledger.free_energy_density == pytest.approx(
        reference.functional.free_energy_density,
        rel=3e-4,
    )
    assert ledger.osmotic_pressure == pytest.approx(
        reference.functional.osmotic_pressure,
        rel=3e-4,
    )


def test_unified_wlc_isotropic_p2_jacobian_has_onsager_plus_meanfield_gain():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=96)
    lengths = np.arange(1, 81, dtype=float)
    density = 2.0
    excluded = 0.7
    strength = 0.4
    persistence = 10.0
    isotropic = evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=density,
        length_cutoff=len(lengths),
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=excluded,
        azimuth_points=96,
    )
    step = 1e-6

    def p2_residual(amplitude):
        field = np.zeros(4)
        field[0] = amplitude
        return evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=lengths,
            molecular_density=density,
            field_coefficients=field,
            lambda_effective=-np.log(isotropic.geometric_ratio),
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=excluded,
            persistence_length=persistence,
            maier_saupe_strength=strength,
        ).field_residuals[0]

    numerical = (p2_residual(step) - p2_residual(-step)) / (2.0 * step)
    aggregate_densities = isotropic.functional.aggregate_densities
    rate = 3.0 / persistence
    scaled = rate * lengths
    chain_response = (
        2.0
        * lengths
        * (scaled - 1.0 + np.exp(-scaled))
        / scaled**2
    )
    susceptibility_density = np.dot(
        lengths * aggregate_densities,
        chain_response,
    )
    expected = 1.0 - (
        np.pi * excluded / 16.0 + strength / 5.0
    ) * susceptibility_density

    assert numerical == pytest.approx(expected, abs=2e-8)


def test_unified_wlc_stationary_free_energy_and_pressure_share_one_ledger():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.arange(1, 5, dtype=float),
        molecular_density=3.0,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
        maier_saupe_strength=0.4,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        state=root.result.state,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        maier_saupe_strength=0.4,
    )
    state = root.result.state
    physical_pressure = (
        state.aggregate_density
        + ledger.excluded_free_energy_density
        + ledger.maier_saupe_free_energy_density
    )
    legendre_pressure = (
        np.dot(state.aggregate_densities, ledger.aggregate_chemical_potentials)
        - ledger.free_energy_density
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-9
    assert state.total_order_parameter > 0.1
    assert ledger.maier_saupe_free_energy_density < 0.0
    assert ledger.osmotic_pressure == pytest.approx(physical_pressure, rel=2e-12)
    assert ledger.osmotic_pressure == pytest.approx(legendre_pressure, rel=2e-12)


def test_unified_wlc_chemical_potential_is_reminimized_density_derivative():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    lengths = np.array([1.0])
    densities = np.array([5.0])
    strength = 0.4
    composition = solve_chapter5_wlc_fixed_composition(
        basis=basis,
        lengths=lengths,
        aggregate_densities=densities,
        initial_field_coefficients=np.array(
            [-2.0, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        persistence_length=1e8,
        excluded_volume_scale=0.7,
        tolerance=1e-10,
        max_iterations=100,
        maier_saupe_strength=strength,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        composition.result.state,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=0.7,
        maier_saupe_strength=strength,
    )
    step = 2e-5
    values = []
    for shifted_densities in (densities - step, densities + step):
        shifted = solve_chapter5_wlc_fixed_composition(
            basis=basis,
            lengths=lengths,
            aggregate_densities=shifted_densities,
            initial_field_coefficients=(
                composition.result.state.field_coefficients
            ),
            persistence_length=1e8,
            excluded_volume_scale=0.7,
            tolerance=1e-10,
            max_iterations=100,
            maier_saupe_strength=strength,
        )
        shifted_ledger = evaluate_chapter5_wlc_free_energy(
            shifted.result.state,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=0.7,
            maier_saupe_strength=strength,
        )
        assert shifted.converged
        values.append(shifted_ledger.free_energy_density)
    numerical = (values[1] - values[0]) / (2.0 * step)

    assert composition.converged
    assert composition.result.state.total_order_parameter > 0.7
    assert numerical == pytest.approx(
        ledger.aggregate_chemical_potentials[0],
        rel=6e-7,
    )


@pytest.mark.parametrize("strength", [-0.1, np.nan])
def test_unified_wlc_public_entries_reject_invalid_meanfield(strength):
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    with pytest.raises(ValueError, match="maier_saupe_strength"):
        evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=np.arange(1, 5, dtype=float),
            molecular_density=1.0,
            field_coefficients=np.zeros(4),
            lambda_effective=1.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
            maier_saupe_strength=strength,
        )


def test_wlc_phase_approaches_rigid_annealed_order_and_pressure():
    basis = even_legendre_wlc_basis(maximum_degree=20, quadrature_points=160)
    wlc = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        tolerance=1e-9,
        max_iterations=60,
    )
    rigid = solve_chapter5_annealed_phase_state(
        grid=basis.grid,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field=np.pi / 4.0 - 0.5 * legendre_p2(basis.grid.nodes),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        tolerance=2e-7,
        max_iterations=40,
        finite_difference_step=2e-5,
        azimuth_points=192,
    )
    wlc_ledger = evaluate_chapter5_wlc_free_energy(
        wlc.result.state,
        1.0,
        0.0,
        1.0,
    )

    assert wlc.converged and rigid.converged
    assert wlc.result.state.total_order_parameter == pytest.approx(
        rigid.result.functional.order_parameters[0],
        abs=2e-3,
    )
    assert wlc_ledger.osmotic_pressure == pytest.approx(
        rigid.result.functional.osmotic_pressure,
        abs=2e-3,
    )


def test_wlc_coexistence_point_eliminates_physical_multiplier():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    point = evaluate_chapter5_wlc_coexistence_point(
        basis=basis,
        lengths=np.arange(1, 4, dtype=float),
        nematic_molecular_density=4.3,
        initial_isotropic_molecular_density=3.1,
        initial_field_coefficients=np.array(
            [-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        phase_max_iterations=60,
        finite_difference_step=1e-5,
        azimuth_points=96,
    )

    assert point.nematic.converged
    assert abs(point.multiplier_residual) < 1e-10
    assert np.isfinite(point.pressure_residual)


def test_wlc_coexistence_closes_ordered_fractionating_root():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 4, dtype=float),
        initial_isotropic_molecular_density=3.1,
        initial_nematic_molecular_density=4.3,
        initial_field_coefficients=np.array(
            [-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=1e-6,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
        azimuth_points=96,
    )

    assert root.converged
    assert (
        root.result.isotropic_molecular_density
        < root.result.nematic_molecular_density
    )
    assert abs(root.result.multiplier_residual) < 1e-6
    assert abs(root.result.pressure_residual) < 1e-6
    assert root.result.nematic.result.state.total_order_parameter > 0.1
    isotropic_mean = (
        root.result.isotropic_molecular_density
        / root.result.isotropic.functional.aggregate_density
    )
    assert root.result.nematic.result.state.mean_length > isotropic_mean


@pytest.mark.parametrize("strength", [0.1, 0.4])
def test_unified_wlc_coexistence_closes_first_order_binodal(strength):
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=128)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 21, dtype=float),
        initial_isotropic_molecular_density=2.5,
        initial_nematic_molecular_density=3.2,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-9,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        finite_difference_step=1e-5,
        azimuth_points=128,
        maier_saupe_strength=strength,
    )
    result = root.result

    assert root.converged
    assert result.isotropic_molecular_density < result.nematic_molecular_density
    assert abs(result.multiplier_residual) < 2e-5
    assert abs(result.pressure_residual) < 2e-5
    assert result.nematic.result.state.total_order_parameter > 0.1
    assert result.tail.normalizable


def test_unified_wlc_refinement_records_both_normalizable_phase_tails():
    scan = scan_chapter5_wlc_refinement(
        persistence_lengths=(10.0,),
        maximum_degrees=(8, 12),
        length_cutoffs=(10, 20),
        quadrature_points=96,
        azimuth_points=96,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        initial_isotropic_molecular_density=2.5,
        initial_nematic_molecular_density=3.2,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        maier_saupe_strength=0.4,
    )

    assert scan.finite_roots_converged
    assert scan.tails_normalizable
    assert all(point.isotropic_tail_exponent < 0.0 for point in scan.points)
    assert all(point.tail_exponent < 0.0 for point in scan.points)


def test_wlc_rigid_monodisperse_binodal_matches_annealed_reference():
    basis = even_legendre_wlc_basis(maximum_degree=20, quadrature_points=160)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.array([1.0]),
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        initial_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
        azimuth_points=160,
    )

    assert root.converged
    assert root.result.isotropic_molecular_density == pytest.approx(
        4.1884,
        rel=3e-3,
    )
    assert root.result.nematic_molecular_density == pytest.approx(
        5.3361,
        rel=3e-3,
    )
    midpoint = 0.5 * (
        root.result.isotropic_molecular_density
        + root.result.nematic_molecular_density
    )
    assert chapter5_wlc_nematic_fraction(root, midpoint) == pytest.approx(0.5)


def test_wlc_refinement_preserves_requested_mode_and_length_order():
    scan = scan_chapter5_wlc_refinement(
        persistence_lengths=(10.0,),
        maximum_degrees=(4, 6),
        length_cutoffs=(2, 3),
        quadrature_points=64,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=3.2,
        initial_nematic_molecular_density=4.3,
        phase_tolerance=1e-7,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=2e-5,
    )

    assert [point.maximum_degree for point in scan.points] == [4, 4, 6, 6]
    assert [point.length_cutoff for point in scan.points] == [2, 3, 2, 3]
    assert all(point.root.converged for point in scan.points)
