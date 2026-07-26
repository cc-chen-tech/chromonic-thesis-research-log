from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_c2_neumann_transport import (
    chapter6_neumann_jet_increment_bound,
    evaluate_chapter6_c2_schur_transport,
)


def test_neumann_jet_increment_uses_the_resolvent_geometric_tail():
    result = chapter6_neumann_jet_increment_bound(
        source_resolvent_jet_norm=5.0,
        lifted_transfer_increment_jet_norm=0.02,
        activity_density_ratio=0.27,
    )

    assert result.closed
    assert math.isclose(result.neumann_ratio, 0.1)
    assert math.isclose(result.increment_upper_bound, 0.15)


def test_neumann_jet_increment_rejects_exhausted_radius():
    with pytest.raises(ValueError, match="Neumann ratio"):
        chapter6_neumann_jet_increment_bound(
            source_resolvent_jet_norm=5.0,
            lifted_transfer_increment_jet_norm=0.2,
            activity_density_ratio=0.27,
        )


def test_schur_transport_closes_without_promoting_all_degree_claims():
    result = evaluate_chapter6_c2_schur_transport(
        jet_radius=1.0,
        source_fixed_slot_frobenius_upper=7.6e-5,
        high_generator_product_lower=0.025,
        normalized_c2_target=4440.0,
        source_first_high_mass_jet_norm=0.1,
        source_second_high_mass_jet_norm=0.1,
        source_mass_susceptibility_inverse_jet_norm=0.1,
        direct_two_high_increment_upper=0.1,
        first_high_mass_increment_upper=0.1,
        second_high_mass_increment_upper=0.1,
        mass_susceptibility_increment_upper=0.1,
    )

    assert result.closed
    assert result.schur_inverse_ratio == pytest.approx(0.01)
    assert result.transported_normalized_c2_upper < result.normalized_c2_target
    assert result.uniform_p16_p18_c2_enclosed
    assert not result.uniform_all_degree_c2_enclosed
    assert not result.continuum_source_enclosed


def test_schur_transport_rejects_susceptibility_inverse_breakdown():
    with pytest.raises(ValueError, match="susceptibility inverse"):
        evaluate_chapter6_c2_schur_transport(
            jet_radius=1.0,
            source_fixed_slot_frobenius_upper=7.6e-5,
            high_generator_product_lower=0.025,
            normalized_c2_target=4440.0,
            source_first_high_mass_jet_norm=0.1,
            source_second_high_mass_jet_norm=0.1,
            source_mass_susceptibility_inverse_jet_norm=2.0,
            direct_two_high_increment_upper=0.1,
            first_high_mass_increment_upper=0.1,
            second_high_mass_increment_upper=0.1,
            mass_susceptibility_increment_upper=0.5,
        )
