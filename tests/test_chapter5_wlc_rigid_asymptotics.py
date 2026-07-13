from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    chapter5_wlc_pole_field_geometry,
    evaluate_chapter5_wlc_harmonic_localization,
    evaluate_chapter5_wlc_rigid_binodal_scaling,
    solve_chapter5_wlc_rigid_binodal_asymptote,
)
from chromonic.chapter5_wlc_population_remainder import (
    derive_chapter5_wlc_population_kernel_conditional_law,
)


def test_modal_pole_geometry_matches_direct_angular_difference():
    basis = even_legendre_wlc_basis(12, 192)
    field = np.array([-1.1, 0.14, -0.025, 0.004, -0.0007, 0.0001])
    geometry = chapter5_wlc_pole_field_geometry(basis, field)
    theta = 2e-4
    mu = np.cos(theta)
    field_at_pole = float(
        np.dot(field, np.sqrt(2.0 * basis.degrees[1:] + 1.0))
    )
    legendre_values = np.array(
        [
            np.polynomial.legendre.legval(
                mu,
                np.eye(int(degree) + 1)[int(degree)],
            )
            for degree in basis.degrees[1:]
        ]
    )
    field_near_pole = float(
        np.dot(
            field,
            np.sqrt(2.0 * basis.degrees[1:] + 1.0) * legendre_values,
        )
    )
    finite_difference_curvature = (
        2.0 * (field_near_pole - field_at_pole) / theta**2
    )

    assert geometry.minimum_field == pytest.approx(field_at_pole, abs=2e-13)
    assert geometry.pole_curvature == pytest.approx(
        finite_difference_curvature,
        rel=2e-6,
    )


def test_harmonic_gap_and_overlap_errors_decrease_with_persistence():
    basis = even_legendre_wlc_basis(80, 256)
    field = np.zeros(40)
    field[0] = -1.0
    gap_errors = []
    overlap_errors = []
    for persistence_length in (100.0, 1000.0, 10000.0):
        harmonic = evaluate_chapter5_wlc_harmonic_localization(
            basis=basis,
            field_coefficients=field,
            persistence_length=persistence_length,
        )
        exact = evaluate_chapter5_wlc_propagator(
            basis=basis,
            lengths=np.array([1.0]),
            field_coefficients=field,
            persistence_length=persistence_length,
        )
        exact_gap = -harmonic.pole_geometry.minimum_field - exact.dominant_eigenvalue
        exact_overlap = float(exact.eigenvectors[0, -1] ** 2)
        gap_errors.append(
            abs(exact_gap / harmonic.spectral_gap - 1.0)
        )
        overlap_errors.append(
            abs(exact_overlap / harmonic.dominant_overlap - 1.0)
        )

    assert np.all(np.diff(gap_errors) < 0.0)
    assert np.all(np.diff(overlap_errors) < 0.0)
    assert gap_errors[-1] < 0.03
    assert overlap_errors[-1] < 0.08


def test_rigid_binodal_constants_close_limiting_balances():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    rho_i = asymptote.isotropic_molecular_density
    ratio_i = asymptote.isotropic_geometric_ratio
    physical_multiplier = -np.log(ratio_i) - 0.5 * np.pi * rho_i
    nematic_pressure = (
        asymptote.nematic_density_amplitude ** (5.0 / 3.0)
        * np.pi ** (1.0 / 3.0)
        / np.sqrt(2.0)
    )
    leading_mass_amplitude = (
        2.0
        * asymptote.stacking_prefactor
        * asymptote.mean_length_amplitude**2
        / asymptote.localization_amplitude
    )

    assert physical_multiplier == pytest.approx(0.0, abs=2e-12)
    assert nematic_pressure == pytest.approx(
        asymptote.isotropic_osmotic_pressure,
        rel=2e-12,
    )
    assert leading_mass_amplitude == pytest.approx(
        asymptote.nematic_density_amplitude,
        rel=2e-12,
    )


def test_rigid_binodal_prediction_has_derived_powers():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    low = evaluate_chapter5_wlc_rigid_binodal_scaling(asymptote, 100.0)
    high = evaluate_chapter5_wlc_rigid_binodal_scaling(asymptote, 10000.0)
    scale = 100.0

    assert high.nematic_molecular_density / low.nematic_molecular_density == pytest.approx(
        scale ** (1.0 / 5.0)
    )
    assert high.nematic_mean_length / low.nematic_mean_length == pytest.approx(
        scale**0.5
    )
    assert high.tail_gap / low.tail_gap == pytest.approx(scale**-0.5)
    assert high.order_parameter_defect / low.order_parameter_defect == pytest.approx(
        scale ** (-4.0 / 5.0)
    )
    assert high.modal_scale / low.modal_scale == pytest.approx(
        scale ** (2.0 / 5.0)
    )


def test_population_kernel_conditional_law_has_baseline_no_fit_constants():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    law = derive_chapter5_wlc_population_kernel_conditional_law(asymptote)

    assert law.tail_gap_amplitude == pytest.approx(1.2651316096, rel=5e-11)
    assert law.omega_amplitude == pytest.approx(1.3744641205, rel=5e-11)
    assert law.omega_amplitude == pytest.approx(
        np.sqrt(asymptote.curvature_amplitude),
        rel=2e-15,
    )
    assert law.omega_amplitude == pytest.approx(
        asymptote.localization_amplitude,
        rel=2e-15,
    )
    assert law.top_two_even_spacing_amplitude == pytest.approx(
        2.7489282410,
        rel=5e-11,
    )
    assert law.r01_amplitude == pytest.approx(0.4602272226, rel=2e-10)
    assert law.r11_amplitude == pytest.approx(0.2118090965, rel=2e-10)
    assert law.r01_power == -3.0 / 10.0
    assert law.r11_power == -3.0 / 5.0
    assert law.claim_label == "conditional_scalar_kernel_law"


def test_population_kernel_conditional_amplitudes_follow_input_laws_algebraically():
    baseline = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    asymptote = replace(
        baseline,
        tail_gap_amplitude=5.0,
        localization_amplitude=3.0,
        curvature_amplitude=9.0,
    )

    law = derive_chapter5_wlc_population_kernel_conditional_law(asymptote)

    assert law.omega_amplitude == 3.0
    assert law.top_two_even_spacing_amplitude == 6.0
    assert law.r01_amplitude == pytest.approx(5.0 / 6.0)
    assert law.r11_amplitude == pytest.approx((5.0 / 6.0) ** 2)


def test_population_kernel_conditional_law_rejects_tiny_relative_mismatch():
    baseline = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    inconsistent = replace(
        baseline,
        curvature_amplitude=1.0e-32,
        localization_amplitude=1.0e-14,
    )

    with pytest.raises(ValueError, match="curvature and localization"):
        derive_chapter5_wlc_population_kernel_conditional_law(inconsistent)


def test_population_kernel_conditional_law_accepts_consistent_tiny_amplitudes():
    baseline = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    consistent = replace(
        baseline,
        tail_gap_amplitude=1.0e-16,
        curvature_amplitude=1.0e-32,
        localization_amplitude=1.0e-16,
    )

    law = derive_chapter5_wlc_population_kernel_conditional_law(consistent)

    assert law.omega_amplitude == pytest.approx(1.0e-16, rel=2e-15)
    assert law.top_two_even_spacing_amplitude == pytest.approx(2.0e-16)
    assert law.r01_amplitude == pytest.approx(0.5)
    assert law.r11_amplitude == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("tail_gap_amplitude", "curvature_amplitude", "derived_name"),
    [
        (np.finfo(float).max, np.nextafter(0.0, 1.0), "r01_amplitude"),
        (np.finfo(float).max, 1.0, "r11_amplitude"),
        (np.nextafter(0.0, 1.0), 1.0, "r01_amplitude"),
        (1.0e-200, 1.0, "r11_amplitude"),
    ],
)
def test_population_kernel_conditional_law_rejects_unrepresentable_derived_amplitudes(
    tail_gap_amplitude,
    curvature_amplitude,
    derived_name,
):
    baseline = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    asymptote = replace(
        baseline,
        tail_gap_amplitude=tail_gap_amplitude,
        curvature_amplitude=curvature_amplitude,
        localization_amplitude=float(np.sqrt(curvature_amplitude)),
    )

    with pytest.raises(ValueError, match=derived_name):
        derive_chapter5_wlc_population_kernel_conditional_law(asymptote)
