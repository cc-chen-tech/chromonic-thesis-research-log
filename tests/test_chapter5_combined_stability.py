import math
from types import SimpleNamespace

import numpy as np
import pytest

from chromonic import chapter5_combined_stability as combined_stability
from chromonic.chapter5_combined_stability import (
    CombinedInteractionControls,
    evaluate_combined_isotropic_stability,
    evaluate_mechanism_softening,
    scan_combined_isotropic_spinodal,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis


@pytest.fixture(scope="module")
def degree_four_basis():
    return chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )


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
