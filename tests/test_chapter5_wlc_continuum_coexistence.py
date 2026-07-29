from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("flint")

from chromonic.chapter5_wlc_arb_coexistence import (
    certify_chapter5_wlc_arb_local_root,
)
from chromonic.chapter5_wlc_continuum_coexistence import (
    Chapter5WLCContinuumSourcePointEvidence,
    evaluate_chapter5_wlc_continuum_coexistence_bridge,
)


P20_CENTER = np.array(
    [
        1.9715789006159528,
        2.3655134575319896,
        -0.6637579295445922,
        -0.05288006094323031,
        -0.007450535404823409,
        -0.00115576851520927,
        -0.0001783751591893984,
        -2.6542134235240752e-05,
        -3.7817772448405646e-06,
        -5.177732112989061e-07,
        -6.862313706822265e-08,
        -8.866819505954499e-09,
        1.3167241623616368,
    ],
    dtype=float,
)


@pytest.fixture(scope="module")
def finite_root():
    return certify_chapter5_wlc_arb_local_root(
        center=P20_CENTER,
        radii=np.full(P20_CENTER.size, 1e-6),
        maximum_degree=20,
        persistence_length=10.0,
        precision_bits=160,
    )


@pytest.fixture
def source_point():
    return Chapter5WLCContinuumSourcePointEvidence(
        beta=1.0,
        stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
        persistence_length=10.0,
        molecular_density=2.365513476625477,
        lambda_effective=1.316724184184267,
        low_energy_radius=0.001195,
        high_energy_radius=0.001695,
        source_signature=(
            "29117930dca121996003f70c1820aaafe7d4459eca138b32889936290c6e1ff5"
        ),
        source_radii_closed=True,
        continuum_source_enclosed=True,
        status="chapter5_wlc_continuum_source_point_enclosed",
    )


def test_p20_and_s24_interfaces_overlap_but_joint_root_stays_open(
    finite_root,
    source_point,
):
    bridge = evaluate_chapter5_wlc_continuum_coexistence_bridge(
        finite_root=finite_root,
        source_point=source_point,
        parent_position=0.5,
    )

    assert bridge.interface_compatible
    assert bridge.finite_modal_unique_root
    assert bridge.continuum_source_point_enclosed
    assert bridge.source_density_strictly_inside_root_box
    assert bridge.source_lambda_strictly_inside_root_box
    assert bridge.endpoint_density_gap_lower > 0.39
    assert bridge.phase_fraction_jacobian_lower == pytest.approx(
        bridge.endpoint_density_gap_lower
    )
    assert bridge.exact_parent_lever_reduction
    assert not bridge.density_parameterized_source_tube
    assert not bridge.thermodynamic_tail_transfer
    assert not bridge.joint_interval_newton
    assert not bridge.continuous_coexistence_root_certified
    assert not bridge.continuum_coercivity
    assert bridge.status == "chapter5_wlc_continuum_coexistence_bridge_ready"


def test_source_point_cannot_claim_a_density_tube(finite_root, source_point):
    with pytest.raises(ValueError, match="point evidence cannot claim"):
        evaluate_chapter5_wlc_continuum_coexistence_bridge(
            finite_root=finite_root,
            source_point=replace(
                source_point,
                density_parameterized_source_tube=True,
            ),
            parent_position=0.5,
        )


def test_bridge_rejects_source_outside_p20_density_box(
    finite_root,
    source_point,
):
    with pytest.raises(ValueError, match="density"):
        evaluate_chapter5_wlc_continuum_coexistence_bridge(
            finite_root=finite_root,
            source_point=replace(
                source_point,
                molecular_density=P20_CENTER[1] + 2e-6,
            ),
            parent_position=0.5,
        )


def test_bridge_rejects_source_outside_p20_multiplier_box(
    finite_root,
    source_point,
):
    with pytest.raises(ValueError, match="multiplier"):
        evaluate_chapter5_wlc_continuum_coexistence_bridge(
            finite_root=finite_root,
            source_point=replace(
                source_point,
                lambda_effective=P20_CENTER[-1] + 2e-6,
            ),
            parent_position=0.5,
        )


def test_bridge_rejects_model_mismatch(finite_root, source_point):
    with pytest.raises(ValueError, match="baseline model"):
        evaluate_chapter5_wlc_continuum_coexistence_bridge(
            finite_root=finite_root,
            source_point=replace(source_point, angular_excluded_scale=0.7),
            parent_position=0.5,
        )


def test_bridge_rejects_uncertified_source(finite_root, source_point):
    with pytest.raises(ValueError, match="continuum source"):
        evaluate_chapter5_wlc_continuum_coexistence_bridge(
            finite_root=finite_root,
            source_point=replace(
                source_point,
                continuum_source_enclosed=False,
                status="chapter5_wlc_continuum_source_point_open",
            ),
            parent_position=0.5,
        )


@pytest.mark.parametrize("position", (-1e-12, 1.0 + 1e-12))
def test_bridge_rejects_parent_outside_tie_line(
    finite_root,
    source_point,
    position,
):
    with pytest.raises(ValueError, match="parent_position"):
        evaluate_chapter5_wlc_continuum_coexistence_bridge(
            finite_root=finite_root,
            source_point=source_point,
            parent_position=position,
        )
