import numpy as np

from chromonic.isotropic import log_factor_stack_distribution, stack_only_distribution


def test_stack_distribution_phase_diagnostic_satisfies_mass_stationarity():
    from chromonic.phase import phase_diagnostic

    dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )

    diagnostic = phase_diagnostic(dist)

    assert np.isclose(diagnostic.osmotic_pressure, dist.total_aggregates)
    assert diagnostic.stationarity_residual < 1e-12
    assert np.allclose(
        diagnostic.stationarity_values,
        np.full_like(diagnostic.lengths, diagnostic.stationarity_constant),
    )


def test_log_factor_distribution_phase_diagnostic_uses_external_partition_terms():
    from chromonic.phase import phase_diagnostic

    lengths = np.arange(1, 9, dtype=float)
    log_factors = -0.03 * lengths**2
    dist = log_factor_stack_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=log_factors,
    )

    correct = phase_diagnostic(dist, log_factors=log_factors)
    omitted = phase_diagnostic(dist)

    assert correct.stationarity_residual < 1e-12
    assert omitted.stationarity_residual > 1e-3


def test_two_phase_residual_is_zero_for_identical_phase_diagnostics():
    from chromonic.phase import phase_diagnostic, two_phase_residual

    dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )
    diagnostic = phase_diagnostic(dist)

    residual = two_phase_residual(diagnostic, diagnostic)

    assert residual.max_chemical_potential_difference == 0.0
    assert residual.osmotic_pressure_difference == 0.0
    assert np.allclose(residual.aggregate_chemical_potential_differences, np.zeros(8))


def test_pressure_matched_residual_removes_uniform_density_scale_difference():
    from chromonic.phase import phase_diagnostic, pressure_matched_residual

    reference_dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )
    lower_density_dist = stack_only_distribution(
        total_molecules=250.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )

    residual = pressure_matched_residual(
        phase_diagnostic(reference_dist),
        phase_diagnostic(lower_density_dist),
    )

    assert np.isclose(residual.pressure_scale_factor, 4.0)
    assert residual.osmotic_pressure_difference == 0.0
    assert residual.max_chemical_potential_difference < 1e-12


def test_pressure_matched_residual_keeps_length_dependent_mismatch():
    from chromonic.phase import phase_diagnostic, pressure_matched_residual

    reference_dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )
    lengths = np.arange(1, 9, dtype=float)
    log_factors = -0.03 * lengths**2
    candidate_dist = log_factor_stack_distribution(
        total_molecules=500.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=log_factors,
    )

    raw_reference = phase_diagnostic(reference_dist)
    raw_candidate = phase_diagnostic(candidate_dist, log_factors=log_factors)
    residual = pressure_matched_residual(raw_reference, raw_candidate)
    expected = (
        raw_candidate.aggregate_chemical_potentials
        + np.log(raw_reference.osmotic_pressure / raw_candidate.osmotic_pressure)
        - raw_reference.aggregate_chemical_potentials
    )

    assert residual.osmotic_pressure_difference == 0.0
    assert np.allclose(residual.aggregate_chemical_potential_differences, expected)
    assert residual.max_chemical_potential_difference > 0.1


def test_projected_residual_recovers_affine_length_mismatch():
    from chromonic.phase import project_length_residual

    lengths = np.arange(1, 6, dtype=float)
    delta_mu = 0.75 - 0.2 * lengths
    projection = project_length_residual(lengths, delta_mu, basis_order=2)

    assert projection.basis_order == 2
    assert np.allclose(projection.coefficients, np.array([0.75, -0.2]))
    assert projection.max_reconstruction_residual < 1e-12


def test_pressure_matched_residual_can_be_projected_to_low_order_targets():
    from chromonic.phase import (
        phase_diagnostic,
        pressure_matched_residual,
        project_length_residual,
    )

    reference_dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )
    lengths = np.arange(1, 9, dtype=float)
    log_factors = -0.03 * lengths**2
    candidate_dist = log_factor_stack_distribution(
        total_molecules=500.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=log_factors,
    )
    residual = pressure_matched_residual(
        phase_diagnostic(reference_dist),
        phase_diagnostic(candidate_dist, log_factors=log_factors),
    )

    projection = project_length_residual(
        residual.lengths,
        residual.aggregate_chemical_potential_differences,
        basis_order=2,
    )

    assert projection.coefficients.shape == (2,)
    assert projection.basis_names == ("1", "l")
    assert projection.max_reconstruction_residual > 0.0


def test_projection_control_fit_recovers_linear_response_of_selected_coefficient():
    from chromonic.phase import fit_projection_coefficient_vs_control

    controls = np.array([1.0, 2.0, 3.0])
    coefficient_rows = np.array(
        [
            [0.1, 3.5],
            [0.2, 3.0],
            [0.3, 2.5],
        ]
    )

    fit = fit_projection_coefficient_vs_control(
        control_values=controls,
        coefficient_rows=coefficient_rows,
        coefficient_index=1,
        control_name="concentration",
    )

    assert fit.control_name == "concentration"
    assert fit.coefficient_index == 1
    assert np.isclose(fit.intercept, 4.0)
    assert np.isclose(fit.slope, -0.5)
    assert np.isclose(fit.estimated_zero_control, 8.0)
    assert fit.max_fit_residual < 1e-12


def test_length_biased_phase_diagnostic_shifts_linear_projection_coefficient():
    from chromonic.phase import (
        length_biased_phase_diagnostic,
        phase_diagnostic,
        pressure_matched_residual,
        project_length_residual,
    )

    reference_dist = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=8,
    )
    lengths = np.arange(1, 9, dtype=float)
    log_factors = -0.03 * lengths**2
    candidate_dist = log_factor_stack_distribution(
        total_molecules=500.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=log_factors,
    )

    reference = phase_diagnostic(reference_dist)
    base_candidate = phase_diagnostic(candidate_dist, log_factors=log_factors)
    biased_candidate = length_biased_phase_diagnostic(
        candidate_dist,
        log_factors=log_factors,
        length_bias=0.25,
    )
    base_projection = project_length_residual(
        reference.lengths,
        pressure_matched_residual(reference, base_candidate).aggregate_chemical_potential_differences,
        basis_order=2,
    )
    biased_projection = project_length_residual(
        reference.lengths,
        pressure_matched_residual(reference, biased_candidate).aggregate_chemical_potential_differences,
        basis_order=2,
    )

    assert np.isclose(
        biased_projection.coefficients[1],
        base_projection.coefficients[1] - 0.25,
    )


def test_constrained_calibration_score_combines_residual_and_length_errors():
    from chromonic.phase import constrained_calibration_score

    score = constrained_calibration_score(
        linear_coefficient=0.5,
        average_length=3.25,
        target_average_length=3.0,
        linear_scale=2.0,
        length_tolerance=0.5,
        projection_residual=0.1,
        projection_residual_scale=0.2,
        length_weight=4.0,
        projection_weight=0.5,
    )

    assert np.isclose(score.linear_error, 0.25)
    assert np.isclose(score.length_error, 0.5)
    assert np.isclose(score.projection_error, 0.5)
    assert np.isclose(score.total_score, 0.25**2 + 4.0 * 0.5**2 + 0.5 * 0.5**2)


def test_constrained_calibration_score_validates_scales_and_weights():
    from chromonic.phase import constrained_calibration_score

    with np.testing.assert_raises(ValueError):
        constrained_calibration_score(
            linear_coefficient=1.0,
            average_length=3.0,
            target_average_length=3.0,
            linear_scale=0.0,
            length_tolerance=0.5,
        )
    with np.testing.assert_raises(ValueError):
        constrained_calibration_score(
            linear_coefficient=1.0,
            average_length=3.0,
            target_average_length=3.0,
            linear_scale=1.0,
            length_tolerance=-0.5,
        )
    with np.testing.assert_raises(ValueError):
        constrained_calibration_score(
            linear_coefficient=1.0,
            average_length=3.0,
            target_average_length=3.0,
            linear_scale=1.0,
            length_tolerance=0.5,
            length_weight=-1.0,
        )


def test_select_best_constrained_calibration_candidate_returns_lowest_score():
    from chromonic.phase import select_best_constrained_calibration_candidate

    candidates = [
        {"label": "short", "linear_coefficient": 0.2, "average_length": 2.0, "projection_residual": 0.0},
        {"label": "near", "linear_coefficient": 0.4, "average_length": 3.1, "projection_residual": 0.0},
        {"label": "far", "linear_coefficient": 0.1, "average_length": 4.5, "projection_residual": 0.0},
    ]

    best = select_best_constrained_calibration_candidate(
        candidates,
        target_average_length=3.0,
        linear_scale=1.0,
        length_tolerance=0.5,
    )

    assert best.candidate["label"] == "near"
    assert np.isclose(best.score.linear_error, 0.4)
    assert np.isclose(best.score.length_error, 0.2)


def test_select_best_constrained_calibration_candidate_validates_inputs():
    from chromonic.phase import select_best_constrained_calibration_candidate

    with np.testing.assert_raises(ValueError):
        select_best_constrained_calibration_candidate(
            [],
            target_average_length=3.0,
            linear_scale=1.0,
            length_tolerance=0.5,
        )
    with np.testing.assert_raises(KeyError):
        select_best_constrained_calibration_candidate(
            [{"linear_coefficient": 1.0, "projection_residual": 0.0}],
            target_average_length=3.0,
            linear_scale=1.0,
            length_tolerance=0.5,
        )
