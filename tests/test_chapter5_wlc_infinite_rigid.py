import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    continue_chapter5_wlc_infinite_rigid_refinement,
    evaluate_chapter5_wlc_infinite_rigid_effective_powers,
)


def _finite_rigid_seed():
    basis = even_legendre_wlc_basis(18, 192)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004] + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=192,
    )
    assert root.converged
    return root


def test_infinite_rigid_refinement_closes_persistence_and_modal_pairs():
    finite = _finite_rigid_seed()
    nematic = finite.result.nematic.result
    schedule = (
        (10.0, (18, 20)),
        (20.0, (22, 24)),
        (30.0, (26, 28)),
    )
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=schedule,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=100,
        coexistence_max_iterations=100,
    )

    assert refinement.schedule == schedule
    assert len(refinement.points) == 6
    assert [point.persistence_length for point in refinement.points] == [
        10.0,
        10.0,
        20.0,
        20.0,
        30.0,
        30.0,
    ]
    assert [point.maximum_degree for point in refinement.points] == [
        18,
        20,
        22,
        24,
        26,
        28,
    ]
    assert refinement.finite_roots_converged
    assert refinement.tails_normalizable
    assert refinement.physical_crossings
    assert refinement.modal_cutoff_converged
    assert np.all(refinement.modal_errors < 5e-4)
    assert refinement.status == "wlc_infinite_rigid_refinement_converged"
    for point in refinement.points:
        result = point.root.result
        assert point.root.converged
        assert point.root.transition_direction == "isotropic_to_nematic"
        assert result.isotropic.tail_exponent < 0.0
        assert result.nematic.result.state.spectral_population.tail_exponent < 0.0
        assert result.nematic.result.state.total_order_parameter > 0.0


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        (((20.0, (22, 24)), (10.0, (26, 28))), "persistence"),
        (((10.0, (18, 20)), (20.0, (18, 22))), "nondecreasing"),
        (((10.0, (17, 20)),), "even"),
        (((10.0, (18,)),), "pair"),
    ],
)
def test_infinite_rigid_refinement_rejects_invalid_schedule(schedule, message):
    with pytest.raises(ValueError, match=message):
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=schedule,
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
        )


def test_infinite_rigid_refinement_rejects_meanfield_strength():
    with pytest.raises(ValueError, match="maier_saupe_strength"):
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=((10.0, (18, 20)),),
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            maier_saupe_strength=0.1,
        )


def _full_rigid_refinement():
    finite = _finite_rigid_seed()
    nematic = finite.result.nematic.result
    return continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=(
            (10.0, (18, 20)),
            (20.0, (22, 24)),
            (30.0, (26, 28)),
            (50.0, (36, 40)),
            (70.0, (40, 42)),
            (100.0, (42, 44)),
            (150.0, (52, 56)),
            (200.0, (56, 58)),
            (300.0, (60, 62)),
        ),
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=120,
        coexistence_max_iterations=120,
    )


def test_infinite_rigid_effective_powers_approach_derived_exponents():
    refinement = _full_rigid_refinement()
    low = evaluate_chapter5_wlc_infinite_rigid_effective_powers(
        refinement,
        left_persistence_length=30.0,
        right_persistence_length=100.0,
    )
    high = evaluate_chapter5_wlc_infinite_rigid_effective_powers(
        refinement,
        left_persistence_length=100.0,
        right_persistence_length=300.0,
    )

    assert refinement.modal_cutoff_converged
    assert high.density_power == pytest.approx(0.1658, abs=2e-3)
    assert high.mean_length_power == pytest.approx(0.4765, abs=2e-3)
    assert high.tail_gap_power == pytest.approx(-0.4977, abs=2e-3)
    assert high.order_defect_power == pytest.approx(-0.8997, abs=3e-3)
    assert high.exponent_bounds_satisfied
    assert high.density_power_error < low.density_power_error
    assert high.mean_length_power_error < low.mean_length_power_error
    assert high.tail_gap_power_error < low.tail_gap_power_error
    assert high.right_scaled.density_scaled < low.right_scaled.density_scaled
    assert high.right_scaled.tail_gap_scaled > low.right_scaled.tail_gap_scaled
    assert high.right_scaled.gap_mean_product < low.right_scaled.gap_mean_product
    assert not high.prefactors_converged
    assert (
        high.status
        == "wlc_infinite_rigid_exponents_converged_prefactors_preasymptotic"
    )
