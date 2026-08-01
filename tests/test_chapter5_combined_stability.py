import math
from types import SimpleNamespace

import numpy as np
import pytest

from chromonic import chapter5_combined_stability as combined_stability
from chromonic.chapter5_combined_stability import (
    CombinedInteractionControls,
    evaluate_combined_mechanical_stability,
    evaluate_combined_ordered_stability,
    evaluate_combined_isotropic_stability,
    evaluate_mechanism_softening,
    scan_combined_isotropic_spinodal,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    classify_chapter6_spherical_wlc_competing_roots,
)


@pytest.fixture(scope="module")
def degree_four_basis():
    return chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )


@pytest.fixture(scope="module")
def degree_four_mixed_competition(degree_four_basis):
    return classify_chapter6_spherical_wlc_competing_roots(
        basis=degree_four_basis,
        molecular_density=2.26104370,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )


def aligned_ordered_source(competition):
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        nonaxisymmetric_norm = np.linalg.norm(
            state.field_coefficients[orders != 0]
        )
        candidates.append((nonaxisymmetric_norm, index))
    return competition.roots[min(candidates)[1]].result


def fake_phase_source(density, pressure, ordered):
    state = SimpleNamespace(
        target_molecular_density=float(density),
        virial_osmotic_pressure=float(pressure),
        second_rank_order_norm=0.5 if ordered else 0.0,
    )
    return SimpleNamespace(state=state)


def test_mechanism_softening_uses_paired_ablations():
    result = evaluate_mechanism_softening(
        combined_curvature=0.2,
        onsager_ablated_curvature=0.5,
        maier_saupe_ablated_curvature=0.3,
    )

    assert result.onsager_softening == pytest.approx(0.3)
    assert result.maier_saupe_softening == pytest.approx(0.1)
    assert result.maier_saupe_fraction == pytest.approx(0.25)

    null = evaluate_mechanism_softening(
        combined_curvature=0.7,
        onsager_ablated_curvature=0.7,
        maier_saupe_ablated_curvature=0.7,
    )
    assert math.isnan(null.maier_saupe_fraction)


def test_interaction_controls_require_finite_nonnegative_values():
    controls = CombinedInteractionControls(
        onsager_scale=0.7,
        maier_saupe_strength=0.4,
    )
    assert controls.onsager_scale == 0.7
    assert controls.maier_saupe_strength == 0.4

    with pytest.raises(ValueError, match="finite and nonnegative"):
        CombinedInteractionControls(-0.1, 0.4)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        CombinedInteractionControls(0.7, math.inf)


def test_isotropic_stability_reports_all_even_degree_blocks(degree_four_basis):
    point = evaluate_combined_isotropic_stability(
        basis=degree_four_basis,
        molecular_density=1.0,
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert point.degrees == (2, 4)
    assert point.minimum_curvatures.shape == (2,)
    assert point.p2_curvature == point.minimum_curvatures[0]
    assert np.isfinite(point.higher_degree_minimum)
    assert point.hessian_step_sign_consistent
    assert point.softening.onsager_softening >= 0.0
    assert point.softening.maier_saupe_softening >= 0.0
    assert point.source.max_abs_residual < 1e-10
    assert not point.minimum_curvatures.flags.writeable


def test_spinodal_scan_requires_adjacent_positive_to_nonpositive_crossing(
    monkeypatch,
):
    samples = iter((0.4, 0.1, -0.2))
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_isotropic_stability",
        lambda **kwargs: SimpleNamespace(p2_curvature=next(samples)),
    )

    result = scan_combined_isotropic_spinodal(
        basis=object(),
        molecular_densities=np.array([1.0, 1.5, 2.0]),
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert result.bracket_found
    assert result.lower_density == 1.5
    assert result.upper_density == 2.0
    assert result.lower_curvature == 0.1
    assert result.upper_curvature == -0.2


@pytest.mark.parametrize(
    ("controls", "zero_channel"),
    (
        (CombinedInteractionControls(0.0, 0.0), "both"),
        (CombinedInteractionControls(0.7, 0.0), "meanfield"),
        (CombinedInteractionControls(0.0, 0.4), "onsager"),
        (CombinedInteractionControls(0.7, 0.4), "neither"),
    ),
)
def test_isotropic_mechanism_endpoints_do_not_invent_missing_channels(
    degree_four_basis,
    controls,
    zero_channel,
):
    point = evaluate_combined_isotropic_stability(
        basis=degree_four_basis,
        molecular_density=1.0,
        controls=controls,
    )

    tolerance = 2e-7
    if zero_channel in ("both", "onsager"):
        assert abs(point.softening.onsager_softening) < tolerance
    if zero_channel in ("both", "meanfield"):
        assert abs(point.softening.maier_saupe_softening) < tolerance
    if zero_channel == "neither":
        assert point.softening.onsager_softening > 0.0
        assert point.softening.maier_saupe_softening > 0.0


def test_higher_degree_instability_overrides_positive_p2(monkeypatch):
    calls = 0

    def fake_blocks(*args, **kwargs):
        nonlocal calls
        calls += 1
        controls = args[2]
        minima = np.array([0.3, -0.1])
        if controls.onsager_scale == 0.0:
            minima[0] += 0.2
        if controls.maier_saupe_strength == 0.0:
            minima[0] += 0.1
        return SimpleNamespace(max_abs_residual=0.0), (2, 4), minima

    monkeypatch.setattr(
        combined_stability,
        "_isotropic_hessian_by_degree",
        fake_blocks,
    )
    point = evaluate_combined_isotropic_stability(
        basis=object(),
        molecular_density=1.0,
        controls=CombinedInteractionControls(0.7, 0.4),
    )

    assert calls == 4
    assert point.p2_curvature > 0.0
    assert point.higher_degree_minimum < 0.0
    assert not point.locally_stable


def test_centered_pressure_derivative_refines_on_same_branch(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=4.0, ordered=True)
    monkeypatch.setattr(
        combined_stability,
        "_resolve_same_branch",
        lambda source, density, order_threshold: (
            fake_phase_source(density=density, pressure=density**2, ordered=True),
            0.0,
        ),
    )

    result = evaluate_combined_mechanical_stability(source)

    assert result.coarse_derivative == pytest.approx(4.0, rel=1e-6)
    assert result.fine_derivative == pytest.approx(4.0, rel=1e-6)
    assert result.maximum_signature_step == 0.0
    assert result.mechanically_stable


def test_negative_pressure_derivative_is_mechanically_unstable(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=-4.0, ordered=True)
    monkeypatch.setattr(
        combined_stability,
        "_resolve_same_branch",
        lambda source, density, order_threshold: (
            fake_phase_source(density=density, pressure=-(density**2), ordered=True),
            0.0,
        ),
    )

    result = evaluate_combined_mechanical_stability(source)

    assert result.coarse_derivative < 0.0
    assert result.fine_derivative < 0.0
    assert result.step_sign_consistent
    assert not result.mechanically_stable


def test_mixed_ordered_root_has_positive_refined_compressibility(
    degree_four_mixed_competition,
):
    source = aligned_ordered_source(degree_four_mixed_competition)

    result = evaluate_combined_mechanical_stability(source)

    assert result.coarse_derivative > 0.0
    assert result.fine_derivative > 0.0
    assert result.step_sign_consistent
    assert result.maximum_signature_step < 0.01
    assert result.mechanically_stable


def test_mixed_ordered_root_closes_goldstone_quotient_at_both_steps(
    degree_four_mixed_competition,
):
    source = aligned_ordered_source(degree_four_mixed_competition)

    result = evaluate_combined_ordered_stability(source)

    assert result.coarse_angular.minimum_nongoldstone_curvature > 0.1
    assert result.fine_angular.minimum_nongoldstone_curvature > 0.1
    assert result.angular_step_difference < 2e-5
    assert result.angular_stable
    assert result.mechanical.mechanically_stable


def test_physical_negative_angular_mode_is_not_discarded(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=4.0, ordered=True)
    certificates = iter(
        (
            SimpleNamespace(
                minimum_nongoldstone_curvature=-1e-3,
                locally_stable=False,
            ),
            SimpleNamespace(
                minimum_nongoldstone_curvature=-1.1e-3,
                locally_stable=False,
            ),
        )
    )
    monkeypatch.setattr(
        combined_stability,
        "evaluate_chapter6_spherical_wlc_axisymmetric_stability",
        lambda source, perturbation_size: next(certificates),
    )
    monkeypatch.setattr(
        combined_stability,
        "evaluate_combined_mechanical_stability",
        lambda source: SimpleNamespace(mechanically_stable=True),
    )

    result = evaluate_combined_ordered_stability(
        source,
        angular_drift_tolerance=2e-4,
    )

    assert result.angular_step_difference == pytest.approx(1e-4)
    assert not result.angular_stable
