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
