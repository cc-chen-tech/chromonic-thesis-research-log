import numpy as np


def test_chapter6_isotropic_orientation_average_matches_pi_over_four():
    from chromonic.chapter6_entropy import orientation_averaged_excluded_volume
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    length = 3.0
    diameter = 0.2

    value = orientation_averaged_excluded_volume(
        grid,
        uniform_odf(grid),
        cylinder_length=length,
        cylinder_diameter=diameter,
        azimuth_points=256,
    )

    assert np.isclose(value, 2.0 * length**2 * diameter * np.pi / 4.0, atol=1e-4)


def test_chapter6_aligned_orientation_average_approaches_parallel_limit():
    from chromonic.chapter6_entropy import (
        parallel_cylinder_excluded_volume,
        orientation_averaged_excluded_volume,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=96)
    length = 3.0
    diameter = 0.2
    aligned = boltzmann_odf(grid, -960.0 * legendre_p2(grid.nodes))
    isotropic_reference = 2.0 * length**2 * diameter * np.pi / 4.0

    value = orientation_averaged_excluded_volume(
        grid,
        aligned,
        cylinder_length=length,
        cylinder_diameter=diameter,
        azimuth_points=256,
    )

    assert parallel_cylinder_excluded_volume(length, diameter) == 0.0
    assert value < 0.05 * isotropic_reference


def test_chapter6_cylinder_mixing_entropy_separates_free_energy_terms():
    from chromonic.chapter6_entropy import cylinder_mixing_entropy_state
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=64)
    density = 1.7
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))

    state = cylinder_mixing_entropy_state(
        grid,
        distribution,
        number_density=density,
        cylinder_length=2.0,
        cylinder_diameter=0.1,
        azimuth_points=192,
    )

    assert np.isclose(
        state.total_free_energy_density,
        state.ideal_mixing_free_energy_density
        + state.orientational_entropy_density
        + state.excluded_volume_free_energy_density,
    )
    assert state.orientation_averaged_excluded_volume > 0.0
    assert np.isclose(
        state.excluded_volume_free_energy_density,
        0.5 * density**2 * state.orientation_averaged_excluded_volume,
    )
    assert state.orientational_entropy_density > 0.0


def test_chapter6_orientation_limit_ledger_connects_isotropic_and_aligned_limits():
    from chromonic.chapter6_entropy import diagnose_chapter6_orientation_limit_ledger
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=72)
    ledger = diagnose_chapter6_orientation_limit_ledger(
        grid,
        kappa_values=(0.0, 4.0, 16.0, 320.0),
        number_density=1.3,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        azimuth_points=256,
    )

    angular = np.array([point.angular_excluded_volume_average for point in ledger.points])
    entropy = np.array([point.orientational_entropy_per_particle for point in ledger.points])
    excluded = np.array([point.excluded_volume_free_energy_density for point in ledger.points])

    assert ledger.limit_statement == "isotropic pi/4 to aligned zero"
    assert ledger.isotropic_pi_over_four_error < 1e-4
    assert ledger.aligned_excluded_volume_ratio < 0.08
    assert np.all(np.diff(angular) < 0.0)
    assert np.all(np.diff(excluded) < 0.0)
    assert np.all(np.diff(entropy) > 0.0)
    assert np.isclose(ledger.points[0].angular_excluded_volume_average, np.pi / 4.0, atol=1e-4)
    assert ledger.points[0].orientational_entropy_per_particle < 1e-12
    assert ledger.points[-1].parallel_limit_excess_volume == 0.0


def test_chapter6_effective_excluded_cell_bridge_recovers_lattice_and_orientation_terms():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_entropy_bridge,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    length = 3.0
    diameter = 0.2
    bridge = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        uniform_odf(grid),
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=length,
        cylinder_diameter=diameter,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    total_cells = 2.0 * length + 100.0
    expected_parallel = 2.0 * length - 1.0
    expected_orientation = 2.0 * length**2 * diameter * np.pi / 4.0
    expected_g_eff = expected_parallel + expected_orientation
    expected_entropy = (
        -2.0 * np.log(2.0 / total_cells)
        - ((total_cells - 2.0 * expected_g_eff) / expected_g_eff)
        * np.log((total_cells - 2.0 * expected_g_eff) / total_cells)
    )

    assert np.isclose(bridge.parallel_lattice_excluded_cells, expected_parallel)
    assert np.isclose(bridge.angular_excluded_cell_contribution, expected_orientation, atol=1e-4)
    assert np.isclose(bridge.effective_excluded_cells, expected_g_eff, atol=1e-4)
    assert np.isclose(bridge.arbitrary_orientation_mixing_entropy_over_kb, expected_entropy, atol=1e-4)
    assert bridge.arbitrary_orientation_mixing_entropy_over_kb < bridge.ideal_dilute_mixing_entropy_over_kb


def test_chapter6_effective_excluded_cell_bridge_approaches_aligned_chapter6_limit():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_entropy_bridge,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=96)
    length = 3.0
    diameter = 0.2
    aligned = boltzmann_odf(grid, -960.0 * legendre_p2(grid.nodes))
    bridge = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        aligned,
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=length,
        cylinder_diameter=diameter,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )

    isotropic_orientation_cells = 2.0 * length**2 * diameter * np.pi / 4.0

    assert bridge.parallel_lattice_excluded_cells == 2.0 * length - 1.0
    assert bridge.angular_excluded_cell_contribution < 0.05 * isotropic_orientation_cells
    assert bridge.effective_excluded_cells < bridge.parallel_lattice_excluded_cells + 0.05 * isotropic_orientation_cells
    assert np.isclose(
        bridge.aligned_chapter6_mixing_entropy_over_kb,
        bridge.parallel_lattice_mixing_entropy_over_kb,
    )


def test_chapter6_arbitrary_orientation_effective_entropy_functional_splits_terms():
    from chromonic.chapter6_entropy import (
        diagnose_chapter6_arbitrary_orientation_effective_entropy_functional,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=96)
    common = dict(
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    isotropic = diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
        grid,
        uniform_odf(grid),
        **common,
    )
    nematic = diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
        grid,
        boltzmann_odf(grid, -8.0 * legendre_p2(grid.nodes)),
        **common,
    )
    aligned = diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
        grid,
        boltzmann_odf(grid, -960.0 * legendre_p2(grid.nodes)),
        **common,
    )

    assert isotropic.closure_kind == "chapter6_g_eff_arbitrary_orientation_entropy"
    assert isotropic.entropy_formula == (
        "S/kB = S_pos[g_eff[f]]/kB - N int f log f"
    )
    assert np.isclose(
        isotropic.effective_excluded_cells,
        isotropic.parallel_lattice_excluded_cells
        + isotropic.angular_excluded_cell_contribution,
    )
    assert isotropic.orientational_free_energy_over_kbt < 1e-12
    assert np.isclose(
        isotropic.total_entropy_over_kb,
        isotropic.positional_mixing_entropy_over_kb,
    )
    assert nematic.angular_excluded_cell_contribution < (
        isotropic.angular_excluded_cell_contribution
    )
    assert nematic.orientational_free_energy_over_kbt > 0.0
    assert nematic.total_free_energy_over_kbt == (
        -nematic.positional_mixing_entropy_over_kb
        + nematic.orientational_free_energy_over_kbt
    )
    assert aligned.angular_excluded_cell_contribution < (
        0.05 * isotropic.angular_excluded_cell_contribution
    )
    assert aligned.aligned_positional_entropy_error < 1e-2
    assert aligned.limit_statement == (
        "isotropic adds pi/4 angular cells; aligned recovers Chapter 6 positional entropy"
    )


def test_chapter6_effective_excluded_cell_thermodynamic_bridge_matches_finite_difference():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_entropy_bridge,
        chapter6_effective_excluded_cell_thermodynamic_bridge,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    distribution = uniform_odf(grid)
    common = dict(
        solvent_cell_count=100.0,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    state = chapter6_effective_excluded_cell_thermodynamic_bridge(
        grid,
        distribution,
        cylinder_count=2.0,
        **common,
    )
    step = 1e-6
    plus = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        distribution,
        cylinder_count=2.0 + step,
        **common,
    )
    minus = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        distribution,
        cylinder_count=2.0 - step,
        **common,
    )
    finite_difference_mu = (
        state.free_energy_over_kbt_from_bridge(plus)
        - state.free_energy_over_kbt_from_bridge(minus)
    ) / (2.0 * step)

    assert np.isclose(state.cylinder_chemical_potential_over_kbt, finite_difference_mu, rtol=1e-6, atol=1e-7)
    assert np.isclose(
        state.osmotic_pressure_proxy_over_kbt,
        state.bridge.cylinder_count * state.cylinder_chemical_potential_over_kbt
        - state.free_energy_over_kbt,
    )


def test_chapter6_effective_cell_mixture_reduces_to_single_length_thermodynamics():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_mixture_thermodynamic_state,
        chapter6_effective_excluded_cell_thermodynamic_bridge,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    distribution = uniform_odf(grid)
    single = chapter6_effective_excluded_cell_thermodynamic_bridge(
        grid,
        distribution,
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    mixture = chapter6_effective_excluded_cell_mixture_thermodynamic_state(
        grid,
        distribution,
        cylinder_counts=np.array([2.0]),
        cylinder_lengths=np.array([3.0]),
        solvent_cell_count=100.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )

    assert np.allclose(mixture.effective_excluded_cells_by_length, [single.bridge.effective_excluded_cells])
    assert np.isclose(mixture.free_energy_over_kbt, single.free_energy_over_kbt)
    assert np.isclose(mixture.cylinder_chemical_potentials_over_kbt[0], single.cylinder_chemical_potential_over_kbt)
    assert np.isclose(mixture.osmotic_pressure_proxy_over_kbt, single.osmotic_pressure_proxy_over_kbt)


def test_chapter6_effective_cell_mixture_chemical_potentials_match_finite_difference():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_mixture_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    distribution = uniform_odf(grid)
    counts = np.array([1.2, 0.7])
    lengths = np.array([2.0, 4.0])
    common = dict(
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    state = chapter6_effective_excluded_cell_mixture_thermodynamic_state(
        grid,
        distribution,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        **common,
    )
    step = 1e-6
    finite_difference_mu = []
    for index in range(len(counts)):
        plus_counts = counts.copy()
        minus_counts = counts.copy()
        plus_counts[index] += step
        minus_counts[index] -= step
        plus = chapter6_effective_excluded_cell_mixture_thermodynamic_state(
            grid,
            distribution,
            cylinder_counts=plus_counts,
            cylinder_lengths=lengths,
            **common,
        )
        minus = chapter6_effective_excluded_cell_mixture_thermodynamic_state(
            grid,
            distribution,
            cylinder_counts=minus_counts,
            cylinder_lengths=lengths,
            **common,
        )
        finite_difference_mu.append(
            (plus.free_energy_over_kbt - minus.free_energy_over_kbt) / (2.0 * step)
        )

    assert np.allclose(
        state.cylinder_chemical_potentials_over_kbt,
        finite_difference_mu,
        rtol=1e-6,
        atol=1e-7,
    )
    assert np.isclose(
        state.osmotic_pressure_proxy_over_kbt,
        np.dot(counts, state.cylinder_chemical_potentials_over_kbt)
        - state.free_energy_over_kbt,
    )


def test_chapter6_effective_cell_pair_matrix_reduces_to_single_length_bridge():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
        chapter6_effective_excluded_cell_thermodynamic_bridge,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    distribution = uniform_odf(grid)
    single = chapter6_effective_excluded_cell_thermodynamic_bridge(
        grid,
        distribution,
        cylinder_count=2.0,
        solvent_cell_count=100.0,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    pair = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        np.vstack([distribution]),
        cylinder_counts=np.array([2.0]),
        cylinder_lengths=np.array([3.0]),
        solvent_cell_count=100.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )

    assert np.isclose(pair.pair_excluded_cell_matrix[0, 0], single.bridge.effective_excluded_cells)
    assert np.isclose(pair.free_energy_over_kbt, single.free_energy_over_kbt)
    assert np.isclose(pair.cylinder_chemical_potentials_over_kbt[0], single.cylinder_chemical_potential_over_kbt)
    assert np.isclose(pair.osmotic_pressure_proxy_over_kbt, single.osmotic_pressure_proxy_over_kbt)


def test_chapter6_effective_cell_pair_matrix_is_symmetric_and_matches_finite_difference():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=64)
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )
    counts = np.array([1.2, 0.7])
    lengths = np.array([2.0, 4.0])
    common = dict(
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=256,
    )
    state = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        distributions,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        **common,
    )
    step = 1e-6
    finite_difference_mu = []
    for index in range(len(counts)):
        plus_counts = counts.copy()
        minus_counts = counts.copy()
        plus_counts[index] += step
        minus_counts[index] -= step
        plus = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
            grid,
            distributions,
            cylinder_counts=plus_counts,
            cylinder_lengths=lengths,
            **common,
        )
        minus = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
            grid,
            distributions,
            cylinder_counts=minus_counts,
            cylinder_lengths=lengths,
            **common,
        )
        finite_difference_mu.append(
            (plus.free_energy_over_kbt - minus.free_energy_over_kbt) / (2.0 * step)
        )

    assert np.allclose(state.pair_angular_excluded_volume_average, state.pair_angular_excluded_volume_average.T)
    assert np.allclose(state.pair_excluded_cell_matrix, state.pair_excluded_cell_matrix.T)
    assert np.allclose(
        state.cylinder_chemical_potentials_over_kbt,
        finite_difference_mu,
        rtol=1e-6,
        atol=1e-7,
    )
    assert np.isclose(
        state.osmotic_pressure_proxy_over_kbt,
        np.dot(counts, state.cylinder_chemical_potentials_over_kbt)
        - state.free_energy_over_kbt,
    )


def test_chapter6_effective_cell_pair_matrix_phase_residual_zero_for_identical_states():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_phase_residual,
        chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )
    state = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        distributions,
        cylinder_counts=np.array([1.2, 0.7]),
        cylinder_lengths=np.array([2.0, 4.0]),
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=192,
    )
    residual = chapter6_effective_excluded_cell_pair_matrix_phase_residual(
        state,
        state,
    )

    assert np.allclose(residual.chemical_potential_residuals, 0.0)
    assert residual.max_chemical_potential_residual == 0.0
    assert residual.pressure_residual == 0.0
    assert residual.fractionation_ratio == 1.0


def test_chapter6_effective_cell_pair_matrix_phase_residual_compares_two_phases():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_phase_residual,
        chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    isotropic_distributions = np.vstack(
        [
            boltzmann_odf(grid, 0.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, 0.0 * legendre_p2(grid.nodes)),
        ]
    )
    nematic_distributions = np.vstack(
        [
            boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )
    common = dict(
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=192,
    )
    isotropic = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        isotropic_distributions,
        cylinder_counts=np.array([1.4, 0.5]),
        **common,
    )
    nematic = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        nematic_distributions,
        cylinder_counts=np.array([1.0, 0.9]),
        **common,
    )
    residual = chapter6_effective_excluded_cell_pair_matrix_phase_residual(
        isotropic,
        nematic,
    )

    expected_fractionation = (
        np.dot(lengths, nematic.cylinder_counts) / np.sum(nematic.cylinder_counts)
    ) / (
        np.dot(lengths, isotropic.cylinder_counts) / np.sum(isotropic.cylinder_counts)
    )

    assert np.allclose(
        residual.chemical_potential_residuals,
        nematic.cylinder_chemical_potentials_over_kbt
        - isotropic.cylinder_chemical_potentials_over_kbt,
    )
    assert np.isclose(
        residual.pressure_residual,
        nematic.osmotic_pressure_proxy_over_kbt
        - isotropic.osmotic_pressure_proxy_over_kbt,
    )
    assert np.isclose(residual.fractionation_ratio, expected_fractionation)
    assert residual.max_chemical_potential_residual > 0.0


def test_chapter6_effective_cell_pair_matrix_cloud_shadow_root_closes_identical_state():
    from chromonic.chapter6_entropy import (
        solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=48)
    distribution = uniform_odf(grid)
    root = solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(
        grid,
        np.vstack([distribution]),
        parent_number_fractions=np.array([1.0]),
        initial_cloud_total_count=2.0,
        initial_shadow_counts=np.array([2.0]),
        cylinder_lengths=np.array([3.0]),
        solvent_cell_count=100.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        shadow_distributions=np.vstack([distribution]),
        root_tolerance=1e-10,
        root_max_iterations=4,
        azimuth_points=192,
    )

    assert root.converged
    assert root.max_abs_residual < 1e-10
    assert np.allclose(root.cloud_counts, [2.0])
    assert np.allclose(root.shadow_counts, [2.0])
    assert np.allclose(root.residual.chemical_potential_residuals, 0.0)
    assert root.residual.pressure_residual == 0.0
    assert root.residual.fractionation_ratio == 1.0
    assert np.isclose(
        root.cloud.free_energy_over_kbt,
        root.shadow.free_energy_over_kbt,
    )


def test_chapter6_effective_cell_pair_matrix_cloud_shadow_root_reduces_nontrivial_residual():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_phase_residual,
        chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
        solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    cloud_distribution = uniform_odf(grid)
    cloud_distributions = np.vstack([cloud_distribution, cloud_distribution])
    shadow_distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    parent_fractions = np.array([0.75, 0.25])
    initial_cloud_total = 1.8
    initial_shadow = np.array([1.1, 0.65])
    common = dict(
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=160,
    )
    initial_cloud = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        cloud_distributions,
        cylinder_counts=initial_cloud_total * parent_fractions,
        **common,
    )
    initial_shadow_state = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        shadow_distributions,
        cylinder_counts=initial_shadow,
        **common,
    )
    initial_residual = chapter6_effective_excluded_cell_pair_matrix_phase_residual(
        initial_cloud,
        initial_shadow_state,
    )
    initial_norm = max(
        abs(initial_residual.pressure_residual),
        initial_residual.max_chemical_potential_residual,
    )

    root = solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(
        grid,
        cloud_distributions,
        parent_number_fractions=parent_fractions,
        initial_cloud_total_count=initial_cloud_total,
        initial_shadow_counts=initial_shadow,
        shadow_distributions=shadow_distributions,
        root_tolerance=1e-9,
        root_max_iterations=12,
        **common,
    )

    assert root.max_abs_residual < initial_norm
    assert root.residual_norm_history[0] == initial_norm
    assert root.residual.fractionation_ratio > 0.0
    assert root.cloud_counts.shape == lengths.shape
    assert root.shadow_counts.shape == lengths.shape
    assert np.all(root.cloud_counts > 0.0)
    assert np.all(root.shadow_counts > 0.0)


def test_chapter6_effective_cell_pair_matrix_variational_derivative_matches_finite_difference():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state,
        chapter6_effective_excluded_cell_pair_matrix_variational_derivative,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, normalize_odf

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    counts = np.array([1.2, 0.7])
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    common = dict(
        cylinder_lengths=lengths,
        cylinder_counts=counts,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=160,
    )
    derivative = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        distributions,
        **common,
    )
    perturbation = legendre_p2(grid.nodes)
    perturbation = perturbation - float(np.dot(grid.weights, perturbation))
    step = 1e-6
    plus = distributions.copy()
    minus = distributions.copy()
    plus[1] = normalize_odf(grid, distributions[1] + step * perturbation)
    minus[1] = normalize_odf(grid, distributions[1] - step * perturbation)

    plus_energy = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        plus,
        **common,
    ).free_energy_over_kbt
    minus_energy = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        minus,
        **common,
    ).free_energy_over_kbt
    finite_difference = (plus_energy - minus_energy) / (2.0 * step)
    predicted = float(
        np.dot(grid.weights, perturbation * derivative.euler_fields[1])
    )

    assert np.isclose(finite_difference, predicted, rtol=2e-6, atol=2e-8)
    assert derivative.max_stationarity_residual > 0.0


def test_chapter6_effective_cell_pair_matrix_coupled_residual_concatenates_phase_and_odf_terms():
    from chromonic.chapter6_entropy import (
        evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual,
    )
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=48)
    distribution = uniform_odf(grid)
    distributions = np.vstack([distribution])
    residual = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=distributions,
        cloud_counts=np.array([2.0]),
        shadow_distributions=distributions,
        shadow_counts=np.array([2.0]),
        cylinder_lengths=np.array([3.0]),
        solvent_cell_count=100.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=192,
    )
    expected_size = 1 + 1 + 2 * len(grid.nodes)

    assert residual.residual_vector.shape == (expected_size,)
    assert np.allclose(residual.phase_residual.chemical_potential_residuals, 0.0)
    assert residual.phase_residual.pressure_residual == 0.0
    assert residual.max_phase_residual == 0.0
    assert residual.max_cloud_stationarity_residual < 1e-6
    assert residual.max_shadow_stationarity_residual < 1e-6
    assert residual.max_abs_residual < 1e-6


def test_chapter6_effective_cell_pair_matrix_coupled_residual_vector_order_is_explicit():
    from chromonic.chapter6_entropy import (
        evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=32)
    lengths = np.array([2.0, 4.0])
    cloud_distributions = np.vstack([uniform_odf(grid), uniform_odf(grid)])
    shadow_distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    residual = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_distributions,
        cloud_counts=np.array([1.2, 0.4]),
        shadow_distributions=shadow_distributions,
        shadow_counts=np.array([0.9, 0.7]),
        cylinder_lengths=lengths,
        solvent_cell_count=100.0,
        cylinder_diameter=0.2,
        solvent_cell_volume=1.0,
        azimuth_points=128,
    )
    phase_size = 1 + len(lengths)
    cloud_size = len(lengths) * len(grid.nodes)

    assert np.isclose(
        residual.residual_vector[0],
        residual.phase_residual.pressure_residual,
    )
    assert np.allclose(
        residual.residual_vector[1:phase_size],
        residual.phase_residual.chemical_potential_residuals,
    )
    assert np.allclose(
        residual.residual_vector[phase_size : phase_size + cloud_size],
        residual.cloud_derivative.stationarity_residuals.ravel(),
    )
    assert np.allclose(
        residual.residual_vector[phase_size + cloud_size :],
        residual.shadow_derivative.stationarity_residuals.ravel(),
    )
    assert residual.max_abs_residual == np.max(np.abs(residual.residual_vector))


def test_chapter6_effective_cell_pair_matrix_natural_step_lowers_free_energy():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_natural_iteration_step,
        chapter6_effective_excluded_cell_pair_matrix_variational_derivative,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    counts = np.array([1.2, 0.7])
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    common = dict(
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        azimuth_points=160,
    )
    before = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        distributions,
        **common,
    )
    updated = chapter6_effective_excluded_cell_pair_matrix_natural_iteration_step(
        grid,
        distributions,
        damping=0.25,
        **common,
    )
    after = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        updated,
        **common,
    )

    assert updated.shape == distributions.shape
    assert np.allclose(updated @ grid.weights, np.ones(len(lengths)))
    assert after.state.free_energy_over_kbt < before.state.free_energy_over_kbt
    assert np.max(np.abs(updated - distributions)) > 0.0


def test_chapter6_effective_cell_pair_matrix_odf_solver_tracks_monotone_free_energy():
    from chromonic.chapter6_entropy import (
        solve_chapter6_effective_excluded_cell_pair_matrix_odf,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    counts = np.array([1.2, 0.7])
    initial = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    result = solve_chapter6_effective_excluded_cell_pair_matrix_odf(
        grid,
        initial,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        damping=0.25,
        tolerance=1e-10,
        max_iterations=8,
        azimuth_points=160,
    )
    history = np.array(result.free_energy_history)

    assert result.iterations == 8
    assert result.distributions.shape == initial.shape
    assert np.allclose(result.distributions @ grid.weights, np.ones(len(lengths)))
    assert np.all(np.diff(history) < 0.0)
    assert result.free_energy_history[-1] < result.free_energy_history[0]
    assert result.step_residual_history[-1] > 0.0


def test_chapter6_arbitrary_orientation_entropy_closure_ledger_relaxes_odf():
    from chromonic.chapter6_entropy import (
        diagnose_chapter6_arbitrary_orientation_entropy_closure,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    counts = np.array([1.2, 0.7])
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )

    ledger = diagnose_chapter6_arbitrary_orientation_entropy_closure(
        grid,
        distributions,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        damping=0.25,
        relaxation_steps=4,
        azimuth_points=160,
    )

    assert ledger.closure_kind == "chapter6_arbitrary_orientation_entropy_closure"
    assert ledger.pair_excluded_cell_matrix.shape == (2, 2)
    assert np.allclose(ledger.pair_excluded_cell_matrix, ledger.pair_excluded_cell_matrix.T)
    assert ledger.max_pair_matrix_asymmetry < 1e-12
    assert np.all(ledger.pair_angular_excluded_cell_contribution > 0.0)
    assert ledger.initial_max_stationarity_residual > 0.0
    assert ledger.relaxed_free_energy_over_kbt < ledger.initial_free_energy_over_kbt
    assert ledger.free_energy_reduction > 0.0
    assert np.all(np.diff(ledger.relaxation.free_energy_history) < 0.0)
    assert np.isfinite(ledger.relaxed_max_stationarity_residual)
    assert ledger.relaxed_max_stationarity_residual > 0.0
    assert np.allclose(ledger.relaxed_distributions @ grid.weights, np.ones(len(lengths)))
    assert ledger.next_problem == "couple_arbitrary_orientation_entropy_to_cloud_shadow_root"


def test_chapter6_pair_matrix_stationarity_corrector_lowers_euler_residual():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([2.0, 4.0])
    counts = np.array([1.2, 0.7])
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )

    step = chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step(
        grid,
        distributions,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        damping=1.0,
        azimuth_points=160,
    )

    assert step.step_kind == "pair_matrix_stationarity_residual_correction_step"
    assert step.accepted
    assert step.accepted_damping > 0.0
    assert step.corrected_max_stationarity_residual < step.initial_max_stationarity_residual
    assert step.stationarity_residual_reduction > 0.0
    assert step.corrected_free_energy_over_kbt > step.initial_free_energy_over_kbt
    assert step.free_energy_cost > 0.0
    assert np.allclose(step.corrected_distributions @ grid.weights, np.ones(len(lengths)))
    assert step.next_problem == "iterate_stationarity_corrector_or_build_coupled_newton"


def test_chapter6_effective_cell_pair_matrix_alternating_step_links_counts_and_odfs():
    from chromonic.chapter6_entropy import (
        iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_once,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])
    cloud_distributions = np.vstack([uniform_odf(grid), uniform_odf(grid)])
    shadow_distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes)),
        ]
    )
    result = iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_once(
        grid,
        cloud_distributions=cloud_distributions,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        shadow_distributions=shadow_distributions,
        odf_damping=0.25,
        odf_steps=4,
        root_tolerance=1e-9,
        root_max_iterations=12,
        azimuth_points=128,
    )

    assert result.root.max_abs_residual < result.initial.max_phase_residual
    assert result.relaxed_cloud_odf.free_energy_history[-1] <= result.relaxed_cloud_odf.free_energy_history[0]
    assert result.relaxed_shadow_odf.free_energy_history[-1] < result.relaxed_shadow_odf.free_energy_history[0]
    assert np.allclose(result.relaxed.cloud.distributions @ grid.weights, np.ones(len(lengths)))
    assert np.allclose(result.relaxed.shadow.distributions @ grid.weights, np.ones(len(lengths)))
    assert result.relaxed.phase_residual.lengths.shape == lengths.shape
    assert result.relaxed.max_abs_residual >= 0.0


def test_chapter6_pair_matrix_cloud_shadow_stationarity_corrected_step_links_phase_root_to_odf_corrector():
    from chromonic.chapter6_entropy import (
        iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])
    cloud_distributions = np.vstack([uniform_odf(grid), uniform_odf(grid)])
    shadow_distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes)),
        ]
    )

    result = iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once(
        grid,
        cloud_distributions=cloud_distributions,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        shadow_distributions=shadow_distributions,
        odf_damping=1.0,
        root_tolerance=1e-9,
        root_max_iterations=12,
        azimuth_points=128,
    )

    assert result.step_kind == "pair_matrix_cloud_shadow_stationarity_corrected_step"
    assert result.root.max_abs_residual < result.initial.max_phase_residual
    assert result.cloud_correction.accepted
    assert result.shadow_correction.accepted
    assert result.corrected.max_cloud_stationarity_residual < result.root_coupled.max_cloud_stationarity_residual
    assert result.corrected.max_shadow_stationarity_residual < result.root_coupled.max_shadow_stationarity_residual
    assert result.corrected.phase_residual.lengths.shape == lengths.shape
    assert result.corrected.max_phase_residual >= 0.0
    assert result.corrected.max_abs_residual >= 0.0
    assert result.next_problem == "build_full_pair_matrix_cloud_shadow_odf_newton"


def test_chapter6_pair_matrix_split_corrector_iteration_records_failure_boundary():
    from chromonic.chapter6_entropy import (
        iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_split,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])
    cloud_distributions = np.vstack([uniform_odf(grid), uniform_odf(grid)])
    shadow_distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes)),
        ]
    )

    result = iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_split(
        grid,
        cloud_distributions=cloud_distributions,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        shadow_distributions=shadow_distributions,
        odf_damping=1.0,
        max_iterations=3,
        root_tolerance=1e-9,
        root_max_iterations=12,
        azimuth_points=128,
    )

    assert result.iteration_kind == "pair_matrix_cloud_shadow_stationarity_corrected_split_iteration"
    assert result.iterations == 2
    assert result.termination_reason == "root_failed"
    assert result.corrected_max_abs_residual_history.shape == (3,)
    assert np.all(np.diff(result.corrected_max_abs_residual_history) < 0.0)
    assert result.final_max_abs_residual < 1e-5
    assert result.final_max_abs_residual < 1e-4 * result.initial_max_abs_residual
    assert result.final == result.steps[-1].corrected
    assert result.next_problem == "replace_split_iteration_with_coupled_newton"


def test_chapter6_pair_matrix_p2_coupled_corrector_updates_counts_and_odfs_together():
    from chromonic.chapter6_entropy import (
        solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])

    result = solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector(
        grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        initial_cloud_p2_strengths=np.array([0.0, 0.0]),
        initial_shadow_p2_strengths=np.array([0.5, 3.0]),
        max_iterations=6,
        root_tolerance=1e-9,
        azimuth_points=128,
    )

    assert result.solver_kind == "pair_matrix_cloud_shadow_p2_coupled_corrector"
    assert result.iterations >= 1
    assert result.final_max_abs_residual < result.initial_max_abs_residual
    assert result.final_max_phase_residual < result.initial_max_phase_residual
    assert result.final_max_shadow_stationarity_residual < result.initial_max_shadow_stationarity_residual
    assert result.corrected_cloud_p2_strengths.shape == lengths.shape
    assert result.corrected_shadow_p2_strengths.shape == lengths.shape
    assert np.all(result.corrected_cloud_counts > 0.0)
    assert np.all(result.corrected_shadow_counts > 0.0)
    assert result.scaled_residual_history[-1] < result.scaled_residual_history[0]
    assert result.next_problem == "extend_p2_corrector_to_multimode_constrained_newton"


def test_chapter6_pair_matrix_multimode_coupled_corrector_improves_p2_ansatz():
    from chromonic.chapter6_entropy import (
        solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector,
        solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])
    common = dict(
        grid=grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        max_iterations=6,
        root_tolerance=1e-9,
        azimuth_points=128,
    )

    p2 = solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector(
        initial_cloud_p2_strengths=np.array([0.0, 0.0]),
        initial_shadow_p2_strengths=np.array([0.5, 3.0]),
        **common,
    )
    multimode = solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector(
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        **common,
    )

    assert multimode.solver_kind == "pair_matrix_cloud_shadow_multimode_coupled_corrector"
    assert np.array_equal(multimode.mode_degrees, np.array([2, 4, 6]))
    assert multimode.corrected_cloud_mode_strengths.shape == (len(lengths), 3)
    assert multimode.corrected_shadow_mode_strengths.shape == (len(lengths), 3)
    assert np.all(multimode.corrected_cloud_counts > 0.0)
    assert np.all(multimode.corrected_shadow_counts > 0.0)
    assert multimode.final_max_abs_residual < p2.final_max_abs_residual
    assert multimode.final_max_shadow_stationarity_residual < p2.final_max_shadow_stationarity_residual
    assert multimode.scaled_residual_history[-1] < multimode.scaled_residual_history[0]
    assert multimode.next_problem == "add_feasibility_barrier_and_continue_multimode_branch"


def test_chapter6_pair_matrix_barrier_multimode_corrector_tracks_feasibility_margin():
    from chromonic.chapter6_entropy import (
        solve_chapter6_effective_excluded_cell_pair_matrix_barrier_multimode_corrector,
        solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])
    common = dict(
        grid=grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=1.8,
        initial_shadow_counts=np.array([1.1, 0.65]),
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        root_tolerance=1e-9,
        azimuth_points=128,
    )

    unconstrained = solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector(
        max_iterations=6,
        **common,
    )
    barrier = solve_chapter6_effective_excluded_cell_pair_matrix_barrier_multimode_corrector(
        max_iterations=10,
        feasibility_margin_floor=0.05,
        barrier_weight=0.1,
        **common,
    )

    assert barrier.solver_kind == "pair_matrix_cloud_shadow_barrier_multimode_corrector"
    assert barrier.iterations >= unconstrained.iterations
    assert barrier.final_max_abs_residual < unconstrained.final_max_abs_residual
    assert barrier.final_max_shadow_stationarity_residual < unconstrained.final_max_shadow_stationarity_residual
    assert barrier.min_remaining_cell_fraction >= barrier.feasibility_margin_floor
    assert np.all(np.asarray(barrier.remaining_cell_fraction_history) >= barrier.feasibility_margin_floor)
    assert barrier.barrier_objective_history[-1] < barrier.barrier_objective_history[0]
    assert barrier.next_problem == "continue_barrier_multimode_branch_over_parent_or_activity"


def test_chapter6_pair_matrix_anchored_barrier_corrector_prevents_count_collapse():
    from chromonic.chapter6_entropy import (
        solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    lengths = np.array([2.0, 4.0])
    initial_cloud_total = 1.8
    initial_shadow_counts = np.array([1.1, 0.65])

    result = solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector(
        grid=grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        initial_cloud_total_count=initial_cloud_total,
        initial_shadow_counts=initial_shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        max_iterations=10,
        root_tolerance=1e-9,
        azimuth_points=128,
        feasibility_margin_floor=0.05,
        minimum_total_count_fraction=0.25,
        count_anchor_weight=0.05,
    )

    assert result.solver_kind == "pair_matrix_cloud_shadow_anchored_barrier_multimode_corrector"
    assert result.final_max_abs_residual < result.initial_max_abs_residual
    assert result.final_cloud_total_count >= 0.25 * initial_cloud_total
    assert result.final_shadow_total_count >= 0.25 * np.sum(initial_shadow_counts)
    assert result.min_total_count_fraction >= result.minimum_total_count_fraction
    assert result.min_remaining_cell_fraction >= result.feasibility_margin_floor
    assert result.anchored_objective_history[-1] < result.anchored_objective_history[0]
    assert result.next_problem == "continue_anchored_barrier_branch_over_parent_density"


def test_chapter6_anchored_barrier_parent_density_continuation_tracks_branch():
    from chromonic.chapter6_entropy import (
        continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    branch = continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density(
        grid=grid,
        parent_number_fractions=np.array([0.75, 0.25]),
        base_cloud_total_count=1.8,
        base_shadow_counts=np.array([1.1, 0.65]),
        parent_density_scale_factors=np.array([1.0, 1.05]),
        cylinder_lengths=np.array([2.0, 4.0]),
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        max_iterations=10,
        root_tolerance=1e-9,
        azimuth_points=128,
        feasibility_margin_floor=0.05,
        minimum_total_count_fraction=0.25,
        count_anchor_weight=0.05,
    )

    assert branch.solver_kind == "pair_matrix_cloud_shadow_anchored_barrier_parent_density_continuation"
    assert np.allclose(branch.parent_density_scale_factors, np.array([1.0, 1.05]))
    assert len(branch.points) == 2
    assert np.all(branch.final_max_abs_residuals < branch.initial_max_abs_residuals)
    assert branch.max_final_abs_residual < 2.0e-5
    assert branch.min_total_count_fraction >= branch.minimum_total_count_fraction
    assert branch.min_remaining_cell_fraction >= branch.feasibility_margin_floor
    assert branch.final_cloud_total_counts[1] > branch.final_cloud_total_counts[0]
    assert branch.final_shadow_total_counts[1] > branch.final_shadow_total_counts[0]
    assert branch.final_pressure_residuals.shape == (2,)
    assert branch.final_max_chemical_potential_residuals.shape == (2,)
    assert branch.final_cloud_stationarity_residuals.shape == (2,)
    assert branch.final_shadow_stationarity_residuals.shape == (2,)
    assert branch.isotropic_mean_lengths.shape == (2,)
    assert branch.nematic_mean_lengths.shape == (2,)
    assert branch.fractionation_ratios.shape == (2,)
    assert branch.parent_phase_fraction_candidates.shape == (2,)
    assert branch.parent_fraction_reconstruction_max_errors.shape == (2,)
    assert branch.phase_fraction_identifiability.shape == (2,)
    assert np.all(np.abs(branch.final_pressure_residuals) <= branch.final_max_abs_residuals)
    assert np.all(branch.final_max_chemical_potential_residuals <= branch.final_max_abs_residuals)
    assert np.all(branch.final_cloud_stationarity_residuals <= branch.final_max_abs_residuals)
    assert np.all(branch.final_shadow_stationarity_residuals <= branch.final_max_abs_residuals)
    assert np.all(branch.parent_phase_fraction_candidates >= 0.0)
    assert np.all(branch.parent_phase_fraction_candidates <= 1.0)
    assert np.all(branch.parent_fraction_reconstruction_max_errors < 1.0e-5)
    assert np.all(branch.phase_fraction_identifiability < 1.0e-5)
    assert np.all(branch.isotropic_mean_lengths > 0.0)
    assert np.all(branch.nematic_mean_lengths > 0.0)
    assert np.allclose(
        branch.fractionation_ratios,
        branch.nematic_mean_lengths / branch.isotropic_mean_lengths,
    )
    assert branch.next_problem == "extend_anchored_parent_density_continuation_to_cloud_shadow_binodal"


def test_chapter6_binodal_residual_vector_adds_lever_rule_to_corrected_point():
    from chromonic.chapter6_entropy import (
        chapter6_effective_excluded_cell_pair_matrix_binodal_residual_vector,
        continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    parent = np.array([0.75, 0.25])
    branch = continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density(
        grid=grid,
        parent_number_fractions=parent,
        base_cloud_total_count=1.8,
        base_shadow_counts=np.array([1.1, 0.65]),
        parent_density_scale_factors=np.array([1.0, 1.05]),
        cylinder_lengths=np.array([2.0, 4.0]),
        solvent_cell_count=120.0,
        cylinder_diameter=0.15,
        solvent_cell_volume=1.0,
        mode_degrees=np.array([2, 4, 6]),
        initial_cloud_mode_strengths=np.zeros((2, 3)),
        initial_shadow_mode_strengths=np.array(
            [
                [0.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ),
        max_iterations=10,
        root_tolerance=1e-9,
        azimuth_points=128,
        feasibility_margin_floor=0.05,
        minimum_total_count_fraction=0.25,
        count_anchor_weight=0.05,
    )

    point = branch.points[0]
    residual = chapter6_effective_excluded_cell_pair_matrix_binodal_residual_vector(
        point,
        parent_number_fractions=parent,
    )

    assert residual.solver_kind == "pair_matrix_cloud_shadow_binodal_residual_vector"
    assert residual.phase_residual_vector.shape == (3,)
    assert residual.lever_rule_residuals.shape == (2,)
    assert residual.residual_vector.shape == (point.final.residual_vector.size + 2,)
    assert residual.block_labels == (
        "pressure",
        "chemical_potentials",
        "cloud_stationarity",
        "shadow_stationarity",
        "lever_rule",
    )
    assert np.isclose(
        residual.phase_residual_vector[0],
        point.final.phase_residual.pressure_residual,
    )
    assert np.allclose(
        residual.phase_residual_vector[1:],
        point.final.phase_residual.chemical_potential_residuals,
    )
    assert np.allclose(
        residual.lever_rule_residuals,
        residual.reconstructed_parent_fractions - parent,
    )
    assert 0.0 <= residual.phase_fraction_candidate <= 1.0
    assert np.isclose(
        residual.max_abs_residual,
        max(point.final.max_abs_residual, residual.max_lever_rule_residual),
    )
    assert residual.next_problem == "solve_binodal_unknowns_instead_of_diagnosing_corrected_point"


def test_chapter6_polydisperse_orientation_entropy_reduces_to_single_length_state():
    from chromonic.chapter6_entropy import (
        cylinder_mixing_entropy_state,
        polydisperse_cylinder_mixing_entropy_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=64)
    density = 1.7
    length = 2.0
    diameter = 0.1
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))

    single = cylinder_mixing_entropy_state(
        grid,
        distribution,
        number_density=density,
        cylinder_length=length,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    poly = polydisperse_cylinder_mixing_entropy_state(
        grid,
        distribution,
        lengths=np.array([length]),
        number_densities=np.array([density]),
        cylinder_diameter=diameter,
        azimuth_points=192,
    )

    assert np.isclose(poly.total_number_density, density)
    assert np.isclose(poly.molecular_length_density, density * length)
    assert np.isclose(poly.length_mixing_free_energy_density, single.ideal_mixing_free_energy_density)
    assert np.isclose(poly.orientational_entropy_density, single.orientational_entropy_density)
    assert np.isclose(poly.excluded_volume_free_energy_density, single.excluded_volume_free_energy_density)
    assert np.isclose(poly.total_free_energy_density, single.total_free_energy_density)


def test_chapter6_polydisperse_orientation_entropy_uses_length_weighted_excluded_volume():
    from chromonic.chapter6_entropy import polydisperse_cylinder_mixing_entropy_state
    from chromonic.odf import axisymmetric_grid, uniform_odf

    grid = axisymmetric_grid(num_points=64)
    lengths = np.array([1.0, 3.0])
    densities = np.array([0.4, 0.2])
    diameter = 0.1

    state = polydisperse_cylinder_mixing_entropy_state(
        grid,
        uniform_odf(grid),
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=256,
    )
    molecular_length_density = float(np.dot(lengths, densities))
    angular_average = np.pi / 4.0
    expected_excluded = diameter * angular_average * molecular_length_density**2

    assert np.isclose(state.total_number_density, np.sum(densities))
    assert np.isclose(state.molecular_length_density, molecular_length_density)
    assert np.isclose(state.angular_excluded_volume_average, angular_average, atol=1e-4)
    assert np.isclose(state.excluded_volume_free_energy_density, expected_excluded, atol=1e-4)
    assert state.orientational_entropy_density < 1e-10


def test_chapter6_length_dependent_odf_entropy_reduces_to_common_odf_state():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        polydisperse_cylinder_mixing_entropy_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    distribution = boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes))
    distributions = np.vstack([distribution, distribution, distribution])

    common = polydisperse_cylinder_mixing_entropy_state(
        grid,
        distribution,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    dependent = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )

    assert np.isclose(dependent.length_mixing_free_energy_density, common.length_mixing_free_energy_density)
    assert np.isclose(dependent.orientational_entropy_density, common.orientational_entropy_density)
    assert np.isclose(dependent.excluded_volume_free_energy_density, common.excluded_volume_free_energy_density)
    assert np.isclose(dependent.total_free_energy_density, common.total_free_energy_density)


def test_chapter6_length_dependent_odf_entropy_matches_explicit_pair_sum():
    from chromonic.chapter6_entropy import length_dependent_cylinder_mixing_entropy_state
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, onsager_kernel_matrix

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 3.0])
    densities = np.array([0.4, 0.2])
    diameter = 0.1
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )

    state = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    kernel = onsager_kernel_matrix(grid, azimuth_points=192)
    expected_pair_sum = 0.0
    for i in range(len(lengths)):
        for j in range(len(lengths)):
            field = np.sum(kernel * distributions[j][None, :], axis=1)
            angular_pair = float(
                np.sum(distributions[i] * grid.weights * field)
            )
            expected_pair_sum += (
                densities[i]
                * densities[j]
                * lengths[i]
                * lengths[j]
                * angular_pair
            )
    expected_excluded = diameter * expected_pair_sum

    assert np.isclose(state.excluded_volume_free_energy_density, expected_excluded)
    assert state.pair_angular_excluded_volume_average.shape == (2, 2)
    assert state.orientational_entropy_density > 0.0


def test_chapter6_length_dependent_odf_variational_derivative_matches_finite_difference():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        length_dependent_cylinder_variational_derivative,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, normalize_odf

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 3.0])
    densities = np.array([0.4, 0.2])
    diameter = 0.1
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes)),
        ]
    )
    derivative = length_dependent_cylinder_variational_derivative(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    perturbation = legendre_p2(grid.nodes)
    perturbation = perturbation - np.dot(grid.weights, perturbation)
    step = 1e-6
    plus = distributions.copy()
    minus = distributions.copy()
    plus[1] = normalize_odf(grid, distributions[1] + step * perturbation)
    minus[1] = normalize_odf(grid, distributions[1] - step * perturbation)

    plus_energy = length_dependent_cylinder_mixing_entropy_state(
        grid,
        plus,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    ).total_free_energy_density
    minus_energy = length_dependent_cylinder_mixing_entropy_state(
        grid,
        minus,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    ).total_free_energy_density
    finite_difference = (plus_energy - minus_energy) / (2.0 * step)
    predicted = densities[1] * float(
        np.dot(grid.weights, perturbation * derivative.euler_fields[1])
    )

    assert np.isclose(finite_difference, predicted, rtol=2e-6, atol=2e-8)


def test_chapter6_length_dependent_odf_natural_step_lowers_free_energy_and_residual():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        length_dependent_cylinder_natural_iteration_step,
        length_dependent_cylinder_variational_derivative,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )
    before = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    before_derivative = length_dependent_cylinder_variational_derivative(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )

    updated = length_dependent_cylinder_natural_iteration_step(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        damping=0.25,
        azimuth_points=192,
    )
    after = length_dependent_cylinder_mixing_entropy_state(
        grid,
        updated,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    after_derivative = length_dependent_cylinder_variational_derivative(
        grid,
        updated,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )

    assert updated.shape == distributions.shape
    assert np.allclose(updated @ grid.weights, np.ones(len(lengths)))
    assert after.total_free_energy_density < before.total_free_energy_density
    assert (
        after_derivative.max_stationarity_residual
        < before_derivative.max_stationarity_residual
    )


def test_chapter6_length_dependent_odf_solver_matches_onsager_fixed_point():
    from chromonic.chapter6_entropy import solve_length_dependent_cylinder_odf
    from chromonic.odf import (
        axisymmetric_grid,
        boltzmann_odf,
        legendre_p2,
        solve_length_dependent_onsager_odf,
    )

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    initial = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    chapter6_result = solve_length_dependent_cylinder_odf(
        grid,
        initial,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=160,
    )
    odf_result = solve_length_dependent_onsager_odf(
        grid,
        lengths,
        initial,
        molecular_weights=lengths * densities,
        concentration=float(np.dot(lengths, densities)),
        excluded_volume_scale=diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=160,
    )

    assert chapter6_result.converged
    assert chapter6_result.iterations > 1
    assert chapter6_result.distributions.shape == initial.shape
    assert np.allclose(chapter6_result.distributions @ grid.weights, np.ones(len(lengths)))
    assert np.all(chapter6_result.distributions > 0.0)
    assert chapter6_result.step_residual_history[-1] < 1e-8
    assert chapter6_result.free_energy_history[-1] < chapter6_result.free_energy_history[0]
    assert (
        chapter6_result.stationarity_residual_history[-1]
        < chapter6_result.stationarity_residual_history[0]
    )
    assert np.allclose(chapter6_result.distributions, odf_result.distributions, atol=5e-7)


def test_chapter6_length_dependent_thermodynamics_match_fixed_odf_finite_difference():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        length_dependent_cylinder_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    thermo = length_dependent_cylinder_thermodynamic_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    step = 1e-6
    plus_densities = densities.copy()
    minus_densities = densities.copy()
    plus_densities[1] += step
    minus_densities[1] -= step
    plus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=plus_densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    ).total_free_energy_density
    minus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=minus_densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    ).total_free_energy_density
    finite_difference = (plus - minus) / (2.0 * step)

    assert np.isclose(
        thermo.aggregate_chemical_potentials[1],
        finite_difference,
        rtol=2e-6,
        atol=2e-8,
    )
    assert np.isclose(
        thermo.osmotic_pressure,
        np.dot(densities, thermo.aggregate_chemical_potentials)
        - thermo.free_energy.total_free_energy_density,
    )
    assert np.isclose(
        thermo.osmotic_pressure,
        thermo.ideal_mixing_pressure + thermo.excluded_volume_pressure,
    )


def test_chapter6_maier_saupe_term_enters_free_energy_and_thermodynamics():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        length_dependent_cylinder_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    strength = 1.7
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    state = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        maier_saupe_strength=strength,
        azimuth_points=192,
    )
    order_parameters = distributions @ (grid.weights * legendre_p2(grid.nodes))
    expected_order_density = float(np.dot(densities * lengths, order_parameters))
    expected_meanfield = -0.5 * strength * expected_order_density**2

    assert np.isclose(state.meanfield_order_density, expected_order_density)
    assert np.allclose(state.order_parameters, order_parameters)
    assert np.isclose(state.meanfield_free_energy_density, expected_meanfield)
    assert np.isclose(
        state.total_free_energy_density,
        state.length_mixing_free_energy_density
        + state.orientational_entropy_density
        + state.excluded_volume_free_energy_density
        + state.meanfield_free_energy_density,
    )

    thermo = length_dependent_cylinder_thermodynamic_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        maier_saupe_strength=strength,
        azimuth_points=192,
    )
    step = 1e-6
    plus_densities = densities.copy()
    minus_densities = densities.copy()
    plus_densities[2] += step
    minus_densities[2] -= step
    plus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=plus_densities,
        cylinder_diameter=diameter,
        maier_saupe_strength=strength,
        azimuth_points=192,
    ).total_free_energy_density
    minus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=minus_densities,
        cylinder_diameter=diameter,
        maier_saupe_strength=strength,
        azimuth_points=192,
    ).total_free_energy_density

    assert np.isclose(
        thermo.aggregate_chemical_potentials[2],
        (plus - minus) / (2.0 * step),
        rtol=2e-6,
        atol=2e-8,
    )
    assert np.isclose(
        thermo.osmotic_pressure,
        thermo.ideal_mixing_pressure
        + thermo.excluded_volume_pressure
        + thermo.meanfield_pressure,
    )


def test_chapter6_parsons_lee_scale_enters_excluded_volume_and_thermodynamics():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        length_dependent_cylinder_thermodynamic_state,
    )
    from chromonic.finite_density import parsons_lee_scale
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    packing_length_scale = 0.2
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    unscaled = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    scaled = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        parsons_lee_packing_length_scale=packing_length_scale,
        azimuth_points=192,
    )
    packing_fraction = packing_length_scale * float(np.dot(lengths, densities))
    expected_scale = parsons_lee_scale(packing_fraction)

    assert np.isclose(scaled.parsons_lee_packing_fraction, packing_fraction)
    assert np.isclose(scaled.parsons_lee_scale, expected_scale)
    assert np.isclose(
        scaled.excluded_volume_free_energy_density,
        expected_scale * unscaled.excluded_volume_free_energy_density,
    )

    thermo = length_dependent_cylinder_thermodynamic_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        parsons_lee_packing_length_scale=packing_length_scale,
        azimuth_points=192,
    )
    step = 1e-6
    plus_densities = densities.copy()
    minus_densities = densities.copy()
    plus_densities[1] += step
    minus_densities[1] -= step
    plus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=plus_densities,
        cylinder_diameter=diameter,
        parsons_lee_packing_length_scale=packing_length_scale,
        azimuth_points=192,
    ).total_free_energy_density
    minus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=minus_densities,
        cylinder_diameter=diameter,
        parsons_lee_packing_length_scale=packing_length_scale,
        azimuth_points=192,
    ).total_free_energy_density

    assert np.isclose(
        thermo.aggregate_chemical_potentials[1],
        (plus - minus) / (2.0 * step),
        rtol=2e-6,
        atol=2e-8,
    )
    assert np.isclose(
        thermo.osmotic_pressure,
        np.dot(densities, thermo.aggregate_chemical_potentials)
        - thermo.free_energy.total_free_energy_density,
    )


def test_chapter6_molecular_osmotic_terms_enter_thermodynamics():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_mixing_entropy_state,
        length_dependent_cylinder_thermodynamic_state,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    molecular_excess = 0.07
    osmotic_offset = 0.03
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    base = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        azimuth_points=192,
    )
    shifted = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        molecular_excess_coefficient=molecular_excess,
        osmotic_offset_free_energy_density=osmotic_offset,
        azimuth_points=192,
    )

    assert np.isclose(
        shifted.molecular_excess_free_energy_density,
        molecular_excess * shifted.molecular_length_density,
    )
    assert np.isclose(
        shifted.total_free_energy_density,
        base.total_free_energy_density
        + shifted.molecular_excess_free_energy_density
        + osmotic_offset,
    )

    thermo = length_dependent_cylinder_thermodynamic_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        molecular_excess_coefficient=molecular_excess,
        osmotic_offset_free_energy_density=osmotic_offset,
        azimuth_points=192,
    )
    step = 1e-6
    plus_densities = densities.copy()
    minus_densities = densities.copy()
    plus_densities[0] += step
    minus_densities[0] -= step
    plus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=plus_densities,
        cylinder_diameter=diameter,
        molecular_excess_coefficient=molecular_excess,
        osmotic_offset_free_energy_density=osmotic_offset,
        azimuth_points=192,
    ).total_free_energy_density
    minus = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=minus_densities,
        cylinder_diameter=diameter,
        molecular_excess_coefficient=molecular_excess,
        osmotic_offset_free_energy_density=osmotic_offset,
        azimuth_points=192,
    ).total_free_energy_density

    assert np.isclose(
        thermo.aggregate_chemical_potentials[0],
        (plus - minus) / (2.0 * step),
        rtol=2e-6,
        atol=2e-8,
    )
    assert np.isclose(thermo.molecular_excess_pressure, 0.0)
    assert np.isclose(thermo.osmotic_offset_pressure, -osmotic_offset)
    assert np.isclose(
        thermo.osmotic_pressure,
        thermo.ideal_mixing_pressure
        + thermo.excluded_volume_pressure
        + thermo.meanfield_pressure
        + thermo.molecular_excess_pressure
        + thermo.osmotic_offset_pressure,
    )


def test_chapter6_maier_saupe_natural_step_increases_length_weighted_order():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_natural_iteration_step,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    diameter = 0.1
    distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.2 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -0.3 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -0.4 * legendre_p2(grid.nodes)),
        ]
    )

    excluded_only = length_dependent_cylinder_natural_iteration_step(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        damping=1.0,
        azimuth_points=192,
    )
    with_meanfield = length_dependent_cylinder_natural_iteration_step(
        grid,
        distributions,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=diameter,
        maier_saupe_strength=8.0,
        damping=1.0,
        azimuth_points=192,
    )
    weights = densities * lengths
    excluded_order_density = float(
        np.dot(weights, excluded_only @ (grid.weights * legendre_p2(grid.nodes)))
    )
    meanfield_order_density = float(
        np.dot(weights, with_meanfield @ (grid.weights * legendre_p2(grid.nodes)))
    )

    assert meanfield_order_density > excluded_order_density


def test_chapter6_converged_odfs_feed_two_phase_residual_and_fractionation():
    from chromonic.chapter6_entropy import (
        length_dependent_cylinder_phase_residual,
        length_dependent_cylinder_thermodynamic_state,
        solve_length_dependent_cylinder_odf,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    iso_densities = np.array([0.45, 0.25, 0.1])
    nem_densities = np.array([0.32, 0.22, 0.14])
    diameter = 0.1
    isotropic_initial = np.vstack([uniform_odf(grid) for _ in lengths])
    nematic_initial = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    isotropic_odf = solve_length_dependent_cylinder_odf(
        grid,
        isotropic_initial,
        lengths=lengths,
        number_densities=iso_densities,
        cylinder_diameter=diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=160,
    )
    nematic_odf = solve_length_dependent_cylinder_odf(
        grid,
        nematic_initial,
        lengths=lengths,
        number_densities=nem_densities,
        cylinder_diameter=diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=160,
    )
    isotropic = length_dependent_cylinder_thermodynamic_state(
        grid,
        isotropic_odf.distributions,
        lengths=lengths,
        number_densities=iso_densities,
        cylinder_diameter=diameter,
        azimuth_points=160,
    )
    nematic = length_dependent_cylinder_thermodynamic_state(
        grid,
        nematic_odf.distributions,
        lengths=lengths,
        number_densities=nem_densities,
        cylinder_diameter=diameter,
        azimuth_points=160,
    )

    residual = length_dependent_cylinder_phase_residual(isotropic, nematic)

    assert isotropic_odf.converged
    assert nematic_odf.converged
    assert residual.lengths.shape == lengths.shape
    assert np.allclose(
        residual.chemical_potential_residuals,
        nematic.aggregate_chemical_potentials - isotropic.aggregate_chemical_potentials,
    )
    assert np.isclose(
        residual.pressure_residual,
        nematic.osmotic_pressure - isotropic.osmotic_pressure,
    )
    assert residual.nematic_mean_length > residual.isotropic_mean_length
    assert np.isclose(
        residual.fractionation_ratio,
        residual.nematic_mean_length / residual.isotropic_mean_length,
    )


def test_chapter6_cloud_shadow_root_closes_pressure_and_length_chemical_potentials():
    from chromonic.chapter6_entropy import (
        solve_length_dependent_cylinder_cloud_shadow_root,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=32)
    lengths = np.array([1.0, 2.0, 4.0])
    parent_densities = np.array([0.45, 0.25, 0.1])
    parent_fractions = parent_densities / np.sum(parent_densities)
    initial_shadow_densities = np.array([0.32, 0.22, 0.14])
    diameter = 0.1
    isotropic_initial = np.vstack([uniform_odf(grid) for _ in lengths])
    nematic_initial = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    root = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=parent_fractions,
        initial_cloud_total_density=float(np.sum(parent_densities)),
        initial_shadow_densities=initial_shadow_densities,
        cylinder_diameter=diameter,
        isotropic_initial_distributions=isotropic_initial,
        nematic_initial_distributions=nematic_initial,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=400,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=128,
    )

    assert root.converged
    assert root.iterations >= 1
    assert root.isotropic_odf.converged
    assert root.nematic_odf.converged
    assert root.max_abs_residual < 1e-8
    assert root.residual_norm_history[-1] < root.residual_norm_history[0]
    assert np.all(root.isotropic_cloud_densities > 0.0)
    assert np.all(root.nematic_shadow_densities > 0.0)
    assert np.allclose(
        root.isotropic_cloud_densities / np.sum(root.isotropic_cloud_densities),
        parent_fractions,
    )
    assert np.isclose(root.residual.pressure_residual, root.residual_vector[0])
    assert np.allclose(
        root.residual.chemical_potential_residuals,
        root.residual_vector[1:],
    )


def test_chapter6_phase_dependent_molecular_osmotic_root_can_fractionate_shadow():
    from chromonic.chapter6_entropy import (
        solve_length_dependent_cylinder_cloud_shadow_root,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf

    grid = axisymmetric_grid(num_points=24)
    lengths = np.array([1.0, 2.0, 4.0])
    parent_densities = np.array([0.45, 0.25, 0.1])
    parent_fractions = parent_densities / np.sum(parent_densities)
    initial_shadow_densities = np.array([0.32, 0.22, 0.14])
    diameter = 0.1
    isotropic_initial = np.vstack([uniform_odf(grid) for _ in lengths])
    nematic_initial = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )

    root = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=parent_fractions,
        initial_cloud_total_density=float(np.sum(parent_densities)),
        initial_shadow_densities=initial_shadow_densities,
        cylinder_diameter=diameter,
        nematic_molecular_excess_coefficient=-0.10,
        nematic_osmotic_offset_free_energy_density=0.03,
        isotropic_initial_distributions=isotropic_initial,
        nematic_initial_distributions=nematic_initial,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=96,
    )

    assert root.converged
    assert root.max_abs_residual < 1e-8
    assert root.residual.fractionation_ratio > 1.05
    assert root.residual.nematic_mean_length > root.residual.isotropic_mean_length
    assert np.all(root.nematic_shadow_densities > 0.0)


def test_chapter6_molecular_osmotic_root_grid_refinement_is_stable():
    from chromonic.chapter6_entropy import (
        diagnose_length_dependent_cylinder_molecular_osmotic_grid_refinement,
    )

    refinement = diagnose_length_dependent_cylinder_molecular_osmotic_grid_refinement(
        lengths=np.array([1.0, 2.0, 4.0]),
        parent_number_densities=np.array([0.45, 0.25, 0.1]),
        initial_shadow_densities=np.array([0.32, 0.22, 0.14]),
        cylinder_diameter=0.1,
        nematic_molecular_excess_coefficient=-0.10,
        nematic_osmotic_offset_free_energy_density=0.03,
        candidate_grid_points=24,
        candidate_azimuth_points=96,
        reference_grid_points=32,
        reference_azimuth_points=128,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
    )

    assert refinement.candidate.root.converged
    assert refinement.reference.root.converged
    assert refinement.reference.root.residual.fractionation_ratio > 1.05
    assert refinement.fractionation_ratio_error < 2e-6
    assert refinement.max_cloud_density_error < 2e-6
    assert refinement.max_shadow_density_error < 2e-6


def test_chapter6_screened_free_energy_model_drives_cloud_root():
    from chromonic.chapter5_residual import Chapter5ScreenedFreeEnergyModel
    from chromonic.chapter6_entropy import (
        solve_length_dependent_cylinder_screened_free_energy_cloud_shadow_root,
    )
    from chromonic.odf import axisymmetric_grid

    model = Chapter5ScreenedFreeEnergyModel(
        short_decay_length_nm=1.37369573512,
        long_decay_length_nm=10.7241363203,
        molecular_baseline=0.00419916406282,
        molecular_short_amplitude=-0.0112900762695,
        molecular_long_amplitude=-0.00696414537084,
        osmotic_baseline=0.00853602053886,
        osmotic_short_amplitude=0.000526289741419,
        osmotic_long_amplitude=0.000324635385886,
    )

    result = solve_length_dependent_cylinder_screened_free_energy_cloud_shadow_root(
        axisymmetric_grid(num_points=24),
        lengths=np.array([1.0, 2.0, 4.0]),
        parent_number_densities=np.array([0.45, 0.25, 0.1]),
        initial_shadow_densities=np.array([0.32, 0.22, 0.14]),
        cylinder_diameter=0.1,
        screened_free_energy_model=model,
        debye_length_nm=9.61,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=96,
    )

    assert result.root.converged
    assert result.root.max_abs_residual < 1e-8
    assert np.isclose(
        result.prediction.nematic_molecular_excess_coefficient,
        result.root.nematic.free_energy.molecular_excess_coefficient,
    )
    assert np.isclose(
        result.prediction.nematic_osmotic_offset_free_energy_density,
        result.root.nematic.free_energy.osmotic_offset_free_energy_density,
    )
    assert result.prediction.nematic_molecular_excess_coefficient < 0.0
    assert result.prediction.nematic_osmotic_offset_free_energy_density > 0.0
    assert result.root.residual.fractionation_ratio > 1.003
    assert (
        result.root.residual.nematic_mean_length
        > result.root.residual.isotropic_mean_length
    )


def test_chapter6_screened_free_energy_amplitude_gap_quantifies_missing_response():
    from chromonic.chapter5_residual import Chapter5ScreenedFreeEnergyModel
    from chromonic.chapter6_entropy import (
        diagnose_length_dependent_cylinder_screened_free_energy_amplitude_gap,
    )
    from chromonic.odf import axisymmetric_grid

    model = Chapter5ScreenedFreeEnergyModel(
        short_decay_length_nm=1.37369573512,
        long_decay_length_nm=10.7241363203,
        molecular_baseline=0.00419916406282,
        molecular_short_amplitude=-0.0112900762695,
        molecular_long_amplitude=-0.00696414537084,
        osmotic_baseline=0.00853602053886,
        osmotic_short_amplitude=0.000526289741419,
        osmotic_long_amplitude=0.000324635385886,
    )

    gap = diagnose_length_dependent_cylinder_screened_free_energy_amplitude_gap(
        axisymmetric_grid(num_points=24),
        lengths=np.array([1.0, 2.0, 4.0]),
        parent_number_densities=np.array([0.45, 0.25, 0.1]),
        initial_shadow_densities=np.array([0.32, 0.22, 0.14]),
        cylinder_diameter=0.1,
        screened_free_energy_model=model,
        debye_length_nm=9.61,
        target_nematic_molecular_excess_coefficient=-0.10,
        target_nematic_osmotic_offset_free_energy_density=0.03,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=96,
    )

    assert gap.screened.root.converged
    assert gap.target.converged
    assert gap.max_abs_residual < 1e-8
    assert 12.0 < gap.molecular_coefficient_amplification < 13.5
    assert 3.0 < gap.osmotic_offset_amplification < 3.5
    assert gap.fractionation_signal_amplification > 15.0
    assert gap.target_fractionation_signal > gap.screened_fractionation_signal


def test_chapter6_screened_free_energy_scale_matches_target_fractionation():
    from chromonic.chapter5_residual import Chapter5ScreenedFreeEnergyModel
    from chromonic.chapter6_entropy import (
        diagnose_length_dependent_cylinder_screened_free_energy_scale_to_target,
    )
    from chromonic.odf import axisymmetric_grid

    model = Chapter5ScreenedFreeEnergyModel(
        short_decay_length_nm=1.37369573512,
        long_decay_length_nm=10.7241363203,
        molecular_baseline=0.00419916406282,
        molecular_short_amplitude=-0.0112900762695,
        molecular_long_amplitude=-0.00696414537084,
        osmotic_baseline=0.00853602053886,
        osmotic_short_amplitude=0.000526289741419,
        osmotic_long_amplitude=0.000324635385886,
    )

    calibration = diagnose_length_dependent_cylinder_screened_free_energy_scale_to_target(
        axisymmetric_grid(num_points=24),
        lengths=np.array([1.0, 2.0, 4.0]),
        parent_number_densities=np.array([0.45, 0.25, 0.1]),
        initial_shadow_densities=np.array([0.32, 0.22, 0.14]),
        cylinder_diameter=0.1,
        screened_free_energy_model=model,
        debye_length_nm=9.61,
        target_nematic_molecular_excess_coefficient=-0.10,
        target_nematic_osmotic_offset_free_energy_density=0.03,
        lower_scale=1.0,
        upper_scale=32.0,
        scale_tolerance=1e-3,
        max_scale_iterations=16,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=96,
    )

    assert calibration.target.converged
    assert calibration.scaled.root.converged
    assert 15.0 < calibration.response_scale < 17.0
    assert calibration.fractionation_ratio_error < 5e-5
    assert calibration.scaled_fractionation_signal > 0.05
    assert calibration.scaled_nematic_molecular_excess_coefficient < -0.12
    assert calibration.scaled_nematic_osmotic_offset_free_energy_density > 0.14


def test_chapter6_molecular_channel_scale_matches_target_without_osmotic_overproduction():
    from chromonic.chapter5_residual import Chapter5ScreenedFreeEnergyModel
    from chromonic.chapter6_entropy import (
        diagnose_length_dependent_cylinder_molecular_channel_scale_to_target,
    )
    from chromonic.odf import axisymmetric_grid

    model = Chapter5ScreenedFreeEnergyModel(
        short_decay_length_nm=1.37369573512,
        long_decay_length_nm=10.7241363203,
        molecular_baseline=0.00419916406282,
        molecular_short_amplitude=-0.0112900762695,
        molecular_long_amplitude=-0.00696414537084,
        osmotic_baseline=0.00853602053886,
        osmotic_short_amplitude=0.000526289741419,
        osmotic_long_amplitude=0.000324635385886,
    )

    calibration = diagnose_length_dependent_cylinder_molecular_channel_scale_to_target(
        axisymmetric_grid(num_points=24),
        lengths=np.array([1.0, 2.0, 4.0]),
        parent_number_densities=np.array([0.45, 0.25, 0.1]),
        initial_shadow_densities=np.array([0.32, 0.22, 0.14]),
        cylinder_diameter=0.1,
        screened_free_energy_model=model,
        debye_length_nm=9.61,
        target_nematic_molecular_excess_coefficient=-0.10,
        fixed_nematic_osmotic_offset_free_energy_density=0.03,
        lower_scale=1.0,
        upper_scale=20.0,
        scale_tolerance=1e-3,
        max_scale_iterations=16,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=96,
    )

    assert calibration.target.converged
    assert calibration.scaled.root.converged
    assert 12.6 < calibration.molecular_response_scale < 12.8
    assert calibration.fractionation_ratio_error < 5e-5
    assert np.isclose(
        calibration.fixed_nematic_osmotic_offset_free_energy_density,
        0.03,
    )
    assert 0.99 < calibration.osmotic_offset_amplification_against_target < 1.01
    assert -0.101 < calibration.scaled_nematic_molecular_excess_coefficient < -0.099


def test_chapter6_molecular_channel_candidate_score_rejects_osmotic_overproduction():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelScaleCalibration,
        diagnose_chapter6_molecular_channel_mechanism_candidate,
    )

    target = Chapter6MolecularChannelScaleCalibration(
        target=None,
        scaled=None,
        target_fractionation_ratio=1.05488528828,
        scaled_fractionation_ratio=1.0548846371,
        fractionation_ratio_error=6.51176051747e-7,
        molecular_response_scale=12.7085876465,
        scaled_nematic_molecular_excess_coefficient=-0.0999989803041,
        fixed_nematic_osmotic_offset_free_energy_density=0.03,
        osmotic_offset_amplification_against_target=1.0,
        lower_scale=1.0,
        upper_scale=20.0,
        iterations=16,
        max_abs_residual=9.28146448587e-14,
    )

    accepted = diagnose_chapter6_molecular_channel_mechanism_candidate(
        target,
        candidate_name="molecular_only_effective_diameter",
        candidate_molecular_response_scale=12.70,
        candidate_osmotic_offset_amplification=1.0,
        max_molecular_relative_error=0.02,
        max_osmotic_amplification_error=0.05,
    )
    uniform = diagnose_chapter6_molecular_channel_mechanism_candidate(
        target,
        candidate_name="uniform_screened_multiplier",
        candidate_molecular_response_scale=16.2890319824,
        candidate_osmotic_offset_amplification=0.148206785005 / 0.03,
        max_molecular_relative_error=0.02,
        max_osmotic_amplification_error=0.05,
    )

    assert accepted.passes
    assert accepted.molecular_scale_matches
    assert accepted.osmotic_offset_matches
    assert not uniform.passes
    assert not uniform.molecular_scale_matches
    assert not uniform.osmotic_offset_matches
    assert uniform.osmotic_amplification_error > 3.0


def test_chapter6_molecular_channel_mechanism_ledger_extracts_coefficient_budget():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelScaleCalibration,
        diagnose_chapter6_molecular_channel_mechanism_ledger,
    )

    calibration = Chapter6MolecularChannelScaleCalibration(
        target=None,
        scaled=None,
        target_fractionation_ratio=1.05488528828,
        scaled_fractionation_ratio=1.0548846371,
        fractionation_ratio_error=6.51176051747e-7,
        molecular_response_scale=12.7085876465,
        scaled_nematic_molecular_excess_coefficient=-0.0999989803041,
        fixed_nematic_osmotic_offset_free_energy_density=0.03,
        osmotic_offset_amplification_against_target=1.0,
        lower_scale=1.0,
        upper_scale=20.0,
        iterations=16,
        max_abs_residual=9.28146448587e-14,
    )

    ledger = diagnose_chapter6_molecular_channel_mechanism_ledger(
        calibration,
        beta=1.0,
    )

    assert np.isclose(ledger.screened_molecular_coefficient, -0.00786861475766)
    assert np.isclose(ledger.target_molecular_coefficient, -0.0999989803041)
    assert np.isclose(ledger.additional_molecular_coefficient, -0.0921303655464)
    assert np.isclose(ledger.equivalent_stacking_shift, -0.0999989803041)
    assert np.isclose(ledger.additional_stacking_shift, -0.0921303655464)
    assert ledger.osmotic_offset_preserved


def test_chapter6_counterion_release_target_inverts_missing_molecular_coefficient():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_release_target,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )

    target = diagnose_chapter6_counterion_release_target(
        ledger,
        salt_mM=1.0,
        reference_salt_mM=100.0,
    )

    assert np.isclose(target.log_salt_ratio, np.log(100.0))
    assert 0.019 < target.released_counterions_per_monomer < 0.021
    assert np.isclose(
        target.predicted_additional_molecular_coefficient,
        ledger.additional_molecular_coefficient,
    )
    assert np.isclose(target.residual, 0.0)
    assert target.osmotic_offset_preserved


def test_chapter6_counterion_release_salt_window_sensitivity_is_logarithmic():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )

    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )

    releases = [point.released_counterions_per_monomer for point in sensitivity.points]
    assert len(sensitivity.points) == 3
    assert releases[0] > releases[1] > releases[2]
    assert np.isclose(releases[0] / releases[1], 2.0)
    assert np.isclose(releases[0] / releases[2], 3.0)
    assert 0.013 < sensitivity.min_released_counterions_per_monomer < 0.014
    assert 0.039 < sensitivity.max_released_counterions_per_monomer < 0.041


def test_chapter6_counterion_binding_feasibility_requires_small_occupancy_shift():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )

    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )

    assert feasibility.all_feasible
    assert 0.019 < feasibility.max_required_bound_fraction_drop_per_site < 0.021
    assert 0.89 < feasibility.min_binding_constant_ratio < 0.91
    assert all(point.feasible for point in feasibility.points)
    assert all(abs(point.coefficient_residual) < 1e-12 for point in feasibility.points)
    assert np.isclose(
        feasibility.points[1].predicted_released_counterions_per_monomer,
        sensitivity.points[1].released_counterions_per_monomer,
    )


def test_chapter6_counterion_binding_feasibility_rejects_too_small_bound_pool():
    from chromonic.chapter6_entropy import (
        Chapter6CounterionReleaseSaltWindowSensitivity,
        Chapter6CounterionReleaseTarget,
        diagnose_chapter6_counterion_binding_feasibility,
    )

    target = Chapter6CounterionReleaseTarget(
        salt_mM=1.0,
        reference_salt_mM=100.0,
        log_salt_ratio=np.log(100.0),
        released_counterions_per_monomer=0.04,
        target_additional_molecular_coefficient=-0.04 * np.log(100.0),
        predicted_additional_molecular_coefficient=-0.04 * np.log(100.0),
        residual=0.0,
        osmotic_offset_preserved=True,
    )
    sensitivity = Chapter6CounterionReleaseSaltWindowSensitivity(
        points=(target,),
        min_released_counterions_per_monomer=0.04,
        max_released_counterions_per_monomer=0.04,
    )

    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.01,
    )

    assert not feasibility.all_feasible
    assert not feasibility.points[0].feasible
    assert np.isnan(feasibility.points[0].binding_constant_ratio)


def test_chapter6_counterion_binding_free_energy_closure_exposes_binding_cost():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )

    closure = diagnose_chapter6_counterion_binding_free_energy_closure(feasibility)

    assert closure.all_feasible
    assert 0.052 < closure.max_langmuir_site_free_energy_difference < 0.053
    assert -1.33 < closure.min_required_binding_bonus_per_released_counterion < -1.32
    assert -1.32 < closure.max_required_binding_bonus_per_released_counterion < -1.31
    first = closure.points[0]
    assert first.langmuir_site_free_energy_difference > 0.0
    assert first.net_counterion_coefficient > first.release_entropy_coefficient
    assert np.isclose(
        first.remaining_coefficient_to_target,
        -first.langmuir_site_free_energy_difference,
    )


def test_chapter6_counterion_order_coupled_binding_closes_bonus_with_small_residual():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_order_coupled_binding_closure,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    free_energy = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )

    closure = diagnose_chapter6_counterion_order_coupled_binding_closure(
        free_energy,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        coefficient_tolerance=1e-3,
    )

    assert 1.64 < closure.min_required_order_coupling < 1.65
    assert 1.65 < closure.candidate_order_coupling < 1.66
    assert 1.65 < closure.max_required_order_coupling < 1.66
    assert closure.max_abs_coefficient_residual < 3e-4
    assert closure.closes_within_tolerance
    assert all(point.coefficient_residual < 3e-4 for point in closure.points)


def test_chapter6_counterion_order_coupled_binding_requires_positive_order_gap():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_order_coupled_binding_closure,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 100.0),),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    closure = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )

    try:
        diagnose_chapter6_counterion_order_coupled_binding_closure(
            closure,
            isotropic_order_parameter=0.8,
            nematic_order_parameter=0.8,
        )
    except ValueError as exc:
        assert "nematic_order_parameter must exceed isotropic_order_parameter" in str(exc)
    else:
        raise AssertionError("nonpositive order gap should fail")


def test_chapter6_counterion_binding_law_with_bonus_coupling_overreleases():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_law_closure,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 100.0),),
    )

    closure = diagnose_chapter6_counterion_binding_law_closure(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        order_coupling=1.6532587862723094,
        coefficient_tolerance=1e-3,
    )

    assert not closure.closes_within_tolerance
    assert closure.points[0].released_counterions_per_monomer > 0.3
    assert closure.max_abs_coefficient_residual > 1.0


def test_chapter6_counterion_binding_law_release_calibration_exposes_two_scales():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_binding_law_release_calibration,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    free_energy = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )

    calibration = diagnose_chapter6_counterion_binding_law_release_calibration(
        free_energy,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
    )

    assert 0.04 < calibration.min_release_matching_order_coupling < 0.05
    assert 0.13 < calibration.max_release_matching_order_coupling < 0.14
    assert calibration.max_release_matching_order_coupling < 0.2
    assert -1.30 < calibration.min_bonus_deficit_per_released_counterion < -1.29
    assert -1.21 < calibration.max_bonus_deficit_per_released_counterion < -1.20


def test_chapter6_counterion_two_channel_binding_closes_target():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_binding_law_release_calibration,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
        diagnose_chapter6_counterion_two_channel_binding_closure,
    )

    ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    free_energy = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )
    calibration = diagnose_chapter6_counterion_binding_law_release_calibration(
        free_energy,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
    )

    closure = diagnose_chapter6_counterion_two_channel_binding_closure(calibration)

    assert closure.closes_within_tolerance
    assert closure.max_abs_coefficient_residual < 1e-12
    assert 0.04 < closure.min_occupancy_order_coupling < 0.05
    assert 0.13 < closure.max_occupancy_order_coupling < 0.14
    assert 1.50 < closure.min_bonus_order_coupling < 1.51
    assert 1.61 < closure.max_bonus_order_coupling < 1.62
    assert all(abs(point.coefficient_residual) < 1e-12 for point in closure.points)


def test_chapter6_counterion_two_channel_thermodynamic_ledger_matches_molecular_excess_form():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_binding_law_release_calibration,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
        diagnose_chapter6_counterion_two_channel_binding_closure,
        diagnose_chapter6_counterion_two_channel_thermodynamic_ledger,
    )

    molecular_ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        molecular_ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    free_energy = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )
    calibration = diagnose_chapter6_counterion_binding_law_release_calibration(
        free_energy,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
    )
    closure = diagnose_chapter6_counterion_two_channel_binding_closure(calibration)
    point = closure.points[1]
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])

    ledger = diagnose_chapter6_counterion_two_channel_thermodynamic_ledger(
        point,
        lengths=lengths,
        number_densities=densities,
    )

    molecular_density = float(np.dot(lengths, densities))
    target_coefficient = point.target_additional_molecular_coefficient
    assert np.isclose(ledger.molecular_length_density, molecular_density)
    assert np.isclose(
        ledger.total_counterion_free_energy_density,
        target_coefficient * molecular_density,
    )
    assert np.allclose(
        ledger.total_counterion_chemical_potentials,
        target_coefficient * lengths,
    )
    assert np.isclose(ledger.release_entropy_pressure, 0.0)
    assert np.isclose(ledger.langmuir_site_pressure, 0.0)
    assert np.isclose(ledger.occupancy_order_bonus_pressure, 0.0)
    assert np.isclose(ledger.extra_order_bonus_pressure, 0.0)
    assert np.isclose(ledger.total_counterion_pressure, 0.0)


def test_chapter6_counterion_bonus_assignment_rejects_reservoir_offset():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_binding_law_release_calibration,
        diagnose_chapter6_counterion_bonus_assignment,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
        diagnose_chapter6_counterion_two_channel_binding_closure,
        diagnose_chapter6_counterion_two_channel_thermodynamic_ledger,
    )

    molecular_ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        molecular_ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    free_energy = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )
    calibration = diagnose_chapter6_counterion_binding_law_release_calibration(
        free_energy,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
    )
    closure = diagnose_chapter6_counterion_two_channel_binding_closure(calibration)
    point = closure.points[1]
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    thermodynamic = diagnose_chapter6_counterion_two_channel_thermodynamic_ledger(
        point,
        lengths=lengths,
        number_densities=densities,
    )

    assignment = diagnose_chapter6_counterion_bonus_assignment(thermodynamic)

    assert np.allclose(
        assignment.molecular_assignment_chemical_potentials,
        point.extra_order_bonus_coefficient * lengths,
    )
    assert np.isclose(assignment.molecular_assignment_pressure, 0.0)
    assert np.allclose(assignment.reservoir_assignment_chemical_potentials, 0.0)
    assert assignment.reservoir_pressure_shift > 0.0
    assert np.isclose(
        assignment.reservoir_pressure_shift,
        -thermodynamic.extra_order_bonus_free_energy_density,
    )
    assert assignment.max_abs_chemical_potential_gap_if_reservoir > 0.04
    assert not assignment.reservoir_preserves_molecular_closure
