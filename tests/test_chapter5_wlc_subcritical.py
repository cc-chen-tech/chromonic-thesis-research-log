import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_phase_residual,
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_bifurcation import (
    evaluate_chapter5_wlc_bifurcation,
    solve_chapter5_wlc_finite_spinodal,
)
from chromonic.chapter5_wlc_subcritical import (
    evaluate_chapter5_wlc_finite_subcritical,
    evaluate_chapter5_wlc_subcritical_spinodal,
    wlc_third_order_time_integral,
)


def test_p2_gaunt_and_third_partition_derivative_are_exact():
    basis = even_legendre_wlc_basis(8, 192)
    assert basis.gaunt_tensors[1, 1, 1] == pytest.approx(
        2.0 * np.sqrt(5.0) / 7.0,
        abs=2e-13,
    )
    lengths = np.array([1.0, 3.0, 10.0])
    integrals = wlc_third_order_time_integral(
        lengths=lengths,
        angular_degree=2,
        persistence_length=10.0,
    )
    step = 2e-3
    values = []
    for multiple in (2.0, 1.0, -1.0, -2.0):
        values.append(
            evaluate_chapter5_wlc_propagator(
                basis=basis,
                lengths=lengths,
                field_coefficients=np.array(
                    [multiple * step, 0.0, 0.0, 0.0]
                ),
                persistence_length=10.0,
            ).log_partition_factors
        )
    numerical_third = (
        values[0] - 2.0 * values[1] + 2.0 * values[2] - values[3]
    ) / (2.0 * step**3)
    analytic_third = (
        -6.0 * basis.gaunt_tensors[1, 1, 1] * integrals
    )

    assert np.allclose(numerical_third, analytic_third, rtol=2e-4)


def test_cubic_coefficient_matches_full_p2_residual_second_derivative():
    basis = even_legendre_wlc_basis(8, 160)
    spinodal = solve_chapter5_wlc_finite_spinodal(
        length_cutoff=160,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    bifurcation = evaluate_chapter5_wlc_bifurcation(
        molecular_density=spinodal.molecular_density,
        length_cutoff=160,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_degrees=(2, 4, 6, 8),
    )
    subcritical = evaluate_chapter5_wlc_finite_subcritical(bifurcation)
    step = 2e-4
    residuals = []
    for field_value in (step, 0.0, -step):
        residuals.append(
            evaluate_chapter5_wlc_phase_residual(
                basis=basis,
                lengths=np.arange(1, 161, dtype=float),
                molecular_density=spinodal.molecular_density,
                field_coefficients=np.array(
                    [field_value, 0.0, 0.0, 0.0]
                ),
                lambda_effective=bifurcation.lambda_effective,
                beta=1.0,
                stacking_energy=0.0,
                excluded_volume_scale=1.0,
                persistence_length=10.0,
            ).field_residuals[0]
        )
    numerical_second = (
        residuals[0] - 2.0 * residuals[1] + residuals[2]
    ) / step**2

    assert numerical_second == pytest.approx(
        2.0 * subcritical.cubic_residual_coefficient,
        rel=2e-4,
    )


@pytest.mark.parametrize("persistence_length", [3.0, 10.0, 30.0, 100.0])
def test_prolate_wlc_branch_is_subcritical(persistence_length):
    state = evaluate_chapter5_wlc_subcritical_spinodal(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=persistence_length,
    )

    assert state.cubic_residual_coefficient > 0.0
    assert state.gain_density_derivative > 0.0
    assert state.field_density_slope > 0.0
    assert state.order_density_slope < 0.0
    density_below = state.spinodal.molecular_density - 1e-3
    predicted_field = state.field_density_slope * (
        density_below - state.spinodal.molecular_density
    )
    assert predicted_field < 0.0
