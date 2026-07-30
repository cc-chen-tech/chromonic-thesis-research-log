import numpy as np


def test_phase_functional_recovers_isotropic_onsager_limit():
    from chromonic.chapter5_binodal import evaluate_chapter5_phase_functional
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=48)
    state = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=np.array([1.0, 2.0, 3.0]),
        aggregate_densities=np.array([0.08, 0.03, 0.01]),
        distributions=np.ones((3, grid.nodes.size)),
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=192,
    )

    assert np.isclose(state.angular_pair_average, np.pi / 4.0, rtol=2e-4)
    assert np.allclose(state.orientational_entropies, 0.0, atol=1e-14)
    assert np.isclose(
        state.osmotic_pressure,
        state.aggregate_density + state.excluded_volume_free_energy_density,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(
        state.osmotic_pressure,
        np.dot(
            state.aggregate_densities,
            state.aggregate_chemical_potentials,
        )
        - state.free_energy_density,
        rtol=1e-12,
        atol=1e-12,
    )


def test_phase_functional_chemical_potentials_match_density_derivatives():
    from chromonic.chapter5_binodal import evaluate_chapter5_phase_functional
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 3.0])
    densities = np.array([0.08, 0.03, 0.01])
    distributions = np.vstack(
        [
            np.exp(0.2 * length * legendre_p2(grid.nodes))
            for length in lengths
        ]
    )

    def evaluate(density_vector: np.ndarray):
        return evaluate_chapter5_phase_functional(
            grid=grid,
            lengths=lengths,
            aggregate_densities=density_vector,
            distributions=distributions,
            beta=1.0,
            stacking_energy=1.4,
            excluded_volume_scale=0.2,
            azimuth_points=192,
        )

    state = evaluate(densities)
    step = 1e-6
    finite_difference_derivatives = []
    for index in range(lengths.size):
        plus = densities.copy()
        minus = densities.copy()
        plus[index] += step
        minus[index] -= step
        finite_difference_derivatives.append(
            (evaluate(plus).free_energy_density - evaluate(minus).free_energy_density)
            / (2.0 * step)
        )

    assert np.allclose(
        finite_difference_derivatives,
        state.aggregate_chemical_potentials,
        rtol=2e-5,
        atol=2e-7,
    )
    assert state.max_odf_residual > 0.0
    assert state.odf_stationarity_status == "trial_odf_not_stationary"


def test_phase_odf_solver_closes_variational_equation():
    from chromonic.chapter5_binodal import solve_chapter5_phase_odf
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 3.0])
    initial_distributions = np.vstack(
        [
            np.exp(4.0 * length * legendre_p2(grid.nodes))
            for length in lengths
        ]
    )
    result = solve_chapter5_phase_odf(
        grid=grid,
        lengths=lengths,
        aggregate_densities=np.array([0.4, 0.2, 0.1]),
        initial_distributions=initial_distributions,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=4.0,
        damping=0.2,
        tolerance=1e-9,
        max_iterations=2000,
        azimuth_points=192,
    )

    assert result.converged
    assert result.state.max_odf_residual < 1e-8
    assert result.state.odf_stationarity_status == "stationary"
    assert np.max(result.state.order_parameters) > 0.2
    assert result.iterations > 0


def test_cloud_shadow_residual_has_balanced_length_resolved_equations():
    from chromonic.chapter5_binodal import (
        evaluate_chapter5_cloud_shadow_residual,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=40)
    parent = np.array([0.6, 0.3, 0.1])
    residual = evaluate_chapter5_cloud_shadow_residual(
        grid=grid,
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_length_probabilities=parent,
        log_cloud_aggregate_density=np.log(0.7),
        log_shadow_aggregate_densities=np.log(np.array([0.35, 0.2, 0.1])),
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=4.0,
        shadow_seed_strength=4.0,
        odf_damping=0.2,
        odf_tolerance=1e-8,
        odf_max_iterations=2000,
        azimuth_points=192,
    )

    assert residual.residual_vector.shape == (parent.size + 1,)
    assert residual.chemical_potential_residuals.shape == parent.shape
    assert residual.cloud.aggregate_densities.shape == parent.shape
    assert residual.shadow.state.aggregate_densities.shape == parent.shape
    assert residual.shadow.converged
    assert residual.odf_converged
    assert np.isfinite(residual.residual_vector).all()


def test_cloud_shadow_root_finds_nontrivial_monodisperse_onsager_pair():
    from chromonic.chapter5_binodal import solve_chapter5_cloud_shadow_root
    from chromonic.odf import axisymmetric_grid

    root = solve_chapter5_cloud_shadow_root(
        grid=axisymmetric_grid(num_points=32),
        lengths=np.array([1.0]),
        parent_length_probabilities=np.array([1.0]),
        initial_log_cloud_aggregate_density=np.log(4.1),
        initial_log_shadow_aggregate_densities=np.log(np.array([4.6])),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=2000,
        root_tolerance=5e-6,
        max_iterations=16,
        finite_difference_step=5e-4,
        azimuth_points=96,
    )

    assert root.converged
    assert root.result.max_abs_residual < 5e-6
    assert root.result.odf_converged
    assert root.result.nontrivial
    assert root.result.shadow.state.aggregate_density > (
        root.result.cloud.aggregate_density
    )
    assert root.result.maximum_shadow_order_parameter > 0.3
    assert root.status == "nontrivial_cloud_shadow_root"


def test_cloud_shadow_parent_continuation_resolves_length_fractionation():
    from chromonic.chapter5_binodal import (
        continue_chapter5_cloud_shadow_parent_path,
    )
    from chromonic.odf import axisymmetric_grid

    start = np.array([0.98, 0.015, 0.005])
    target = np.array([0.6, 0.3, 0.1])
    parent_path = tuple(
        (1.0 - value) * start + value * target
        for value in np.linspace(0.0, 1.0, 11)
    )
    continuation = continue_chapter5_cloud_shadow_parent_path(
        grid=axisymmetric_grid(num_points=16),
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_path=parent_path,
        initial_log_cloud_aggregate_density=np.log(3.1),
        initial_log_shadow_aggregate_densities=np.log(
            np.array([1.44180215, 0.27379977, 1.60637655])
        ),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=800,
        root_tolerance=2e-4,
        root_max_iterations=30,
        finite_difference_step=5e-4,
        azimuth_points=32,
    )

    assert continuation.converged
    assert len(continuation.points) == len(parent_path)
    assert continuation.max_abs_residual < 2e-4
    final = continuation.points[-1]
    assert final.mean_length_fractionation_ratio > 1.4
    assert final.shadow_length_probabilities[-1] > 0.45
    assert final.shadow_length_probabilities[-1] > final.parent_length_probabilities[-1]
    assert all(point.root.result.nontrivial for point in continuation.points)


def test_interior_residual_enforces_full_length_lever_rule():
    from chromonic.chapter5_binodal import (
        evaluate_chapter5_interior_binodal_residual,
    )
    from chromonic.odf import axisymmetric_grid

    parent_probabilities = np.array([0.6, 0.3, 0.1])
    parent_densities = 1.42 * parent_probabilities
    nematic_densities = 1.57498 * np.array(
        [0.22337384, 0.30935415, 0.46727201]
    )
    fraction = 0.1
    residual = evaluate_chapter5_interior_binodal_residual(
        grid=axisymmetric_grid(num_points=16),
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_aggregate_densities=parent_densities,
        log_nematic_aggregate_densities=np.log(nematic_densities),
        nematic_fraction_logit=np.log(fraction / (1.0 - fraction)),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=800,
        azimuth_points=32,
    )

    assert residual.residual_vector.shape == (parent_densities.size + 1,)
    assert residual.chemical_potential_residuals.shape == parent_densities.shape
    assert residual.lever_rule_residuals.shape == parent_densities.shape
    assert np.max(np.abs(residual.lever_rule_residuals)) < 1e-14
    assert np.all(residual.isotropic_aggregate_densities > 0.0)
    assert residual.nematic.converged
    assert np.isclose(residual.nematic_fraction, fraction)


def test_interior_root_recovers_monodisperse_tie_line_midpoint():
    from chromonic.chapter5_binodal import (
        solve_chapter5_cloud_shadow_root,
        solve_chapter5_interior_binodal_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=24)
    common = dict(
        grid=grid,
        lengths=np.array([1.0]),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=2000,
        azimuth_points=64,
    )
    cloud = solve_chapter5_cloud_shadow_root(
        parent_length_probabilities=np.array([1.0]),
        initial_log_cloud_aggregate_density=np.log(4.1),
        initial_log_shadow_aggregate_densities=np.log(np.array([4.6])),
        root_tolerance=5e-6,
        max_iterations=16,
        finite_difference_step=5e-4,
        **common,
    )
    rho_i = cloud.result.cloud.aggregate_density
    rho_n = cloud.result.shadow.state.aggregate_density
    parent = np.array([0.5 * (rho_i + rho_n)])
    root = solve_chapter5_interior_binodal_root(
        parent_aggregate_densities=parent,
        initial_log_nematic_aggregate_densities=np.log(np.array([rho_n])),
        initial_nematic_fraction_logit=0.0,
        root_tolerance=1e-5,
        max_iterations=12,
        finite_difference_step=5e-4,
        **common,
    )

    assert cloud.converged
    assert root.converged
    assert root.result.max_abs_residual < 1e-5
    assert root.result.max_abs_lever_rule_residual < 1e-14
    assert np.isclose(root.result.nematic_fraction, 0.5, atol=2e-3)
    assert np.isclose(
        root.result.isotropic.aggregate_density,
        rho_i,
        rtol=2e-3,
    )
    assert np.isclose(
        root.result.nematic.state.aggregate_density,
        rho_n,
        rtol=2e-3,
    )
    assert root.status == "nontrivial_interior_binodal_root"


def test_interior_continuation_tracks_phase_fraction_and_fractionation():
    from chromonic.chapter5_binodal import (
        continue_chapter5_interior_binodal,
        solve_chapter5_interior_binodal_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=16)
    lengths = np.array([1.0, 2.0, 3.0])
    parent_probabilities = np.array([0.6, 0.3, 0.1])
    common = dict(
        grid=grid,
        lengths=lengths,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=800,
        root_tolerance=2e-4,
        max_iterations=30,
        finite_difference_step=5e-4,
        azimuth_points=32,
    )
    initial_fraction = 0.07175
    initial = solve_chapter5_interior_binodal_root(
        parent_aggregate_densities=1.42 * parent_probabilities,
        initial_log_nematic_aggregate_densities=np.log(
            1.57498090395
            * np.array([0.223373840646, 0.309354145169, 0.467272014185])
        ),
        initial_nematic_fraction_logit=np.log(
            initial_fraction / (1.0 - initial_fraction)
        ),
        **common,
    )
    parent_path = tuple(
        total * parent_probabilities
        for total in (1.44, 1.48, 1.54, 1.58)
    )
    continuation = continue_chapter5_interior_binodal(
        parent_path=parent_path,
        initial_root=initial,
        **common,
    )

    assert initial.converged
    assert continuation.converged
    assert len(continuation.points) == len(parent_path)
    fractions = np.array(
        [point.root.result.nematic_fraction for point in continuation.points]
    )
    assert np.all(np.diff(fractions) > 0.0)
    assert fractions[-1] > 0.08
    assert continuation.points[-1].mean_length_fractionation_ratio > 1.5
    assert continuation.max_abs_residual < 2e-4
    assert continuation.max_abs_lever_rule_residual < 1e-14


def test_interior_binodal_is_stable_under_angular_grid_refinement():
    from chromonic.chapter5_binodal import (
        diagnose_chapter5_interior_grid_refinement,
    )

    refinement = diagnose_chapter5_interior_grid_refinement(
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_aggregate_densities=1.58 * np.array([0.6, 0.3, 0.1]),
        initial_nematic_aggregate_densities=(
            1.75725146803
            * np.array([0.232577244755, 0.351436910873, 0.415985844372])
        ),
        initial_nematic_fraction=0.0881510468328,
        angular_refinements=((16, 32), (24, 64), (32, 96)),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=2e-7,
        odf_max_iterations=1600,
        root_tolerance=5e-5,
        root_max_iterations=30,
        finite_difference_step=3e-4,
    )

    assert refinement.converged
    assert len(refinement.points) == 3
    assert refinement.max_nematic_fraction_spread < 0.002
    assert refinement.max_mean_length_fractionation_spread < 0.005
    assert refinement.max_isotropic_composition_spread < 0.002
    assert refinement.max_nematic_composition_spread < 0.003
    assert refinement.max_abs_lever_rule_residual < 1e-14
    assert refinement.status == "angular_grid_refinement_stable"


def test_cloud_shadow_length_cutoff_exposes_long_tail_nonconvergence():
    from chromonic.chapter5_binodal import (
        diagnose_chapter5_cloud_shadow_length_cutoff_refinement,
    )

    refinement = diagnose_chapter5_cloud_shadow_length_cutoff_refinement(
        geometric_ratio=1.0 / 3.0,
        length_cutoffs=(3, 4, 5, 6),
        initial_cloud_aggregate_density=1.600850754566132,
        initial_shadow_aggregate_densities=np.array(
            [0.42227678, 0.4752799, 0.86242522]
        ),
        grid_points=16,
        azimuth_points=32,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=1400,
        root_tolerance=2e-4,
        root_max_iterations=60,
        finite_difference_step=5e-4,
    )

    assert refinement.converged
    assert len(refinement.points) == 4
    assert np.all(np.diff(refinement.cloud_densities) < 0.0)
    assert np.all(np.diff(refinement.mean_length_fractionation_ratios) > 0.0)
    assert refinement.mean_length_fractionation_ratios[-1] > 2.5
    assert refinement.longest_shadow_fractions[-1] > 0.25
    assert refinement.max_mean_length_fractionation_spread > 0.9
    assert refinement.tail_enrichment_slopes.shape == (4,)
    assert np.all(refinement.tail_log_ratio_margins > 0.0)
    assert np.all(refinement.tail_effective_length_ratios > 1.0)
    assert refinement.tail_log_ratio_margins[-1] > 0.3
    assert refinement.tail_normalizability_status == (
        "shadow_tail_non_normalizable_under_exponential_fit"
    )
    assert refinement.status == "length_cutoff_not_converged_long_tail_dominant"
