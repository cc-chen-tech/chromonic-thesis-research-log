from __future__ import annotations

from types import SimpleNamespace

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_c2_schur_increment import (
    evaluate_chapter6_arb_c2_schur_quartet_increment,
)


def _constant_directional_jets(value):
    arb, _, _ = _load_flint()
    frame = chapter6_p2468_anchored_quadratic_frame()
    return tuple(
        SimpleNamespace(
            direct_two_high_series=(arb(value), arb(0), arb(0)),
            first_high_mass_series=(arb("0.01"), arb(0), arb(0)),
            second_high_mass_series=(arb("0.02"), arb(0), arb(0)),
            mass_susceptibility_series=(arb("8.0"), arb(0), arb(0)),
            fixed_mass_two_high_series=(arb(value), arb(0), arb(0)),
            closed=True,
        )
        for _ in frame.directions
    ), frame


def test_zero_schur_quartet_increment_closes_cell_transport():
    source, frame = _constant_directional_jets("0.001")
    cell, _ = _constant_directional_jets("0.001")

    result = evaluate_chapter6_arb_c2_schur_quartet_increment(
        source_directional_jets=source,
        cell_directional_jets=cell,
        frame=frame,
        jet_radius=0.01,
        high_generator_product_lower=0.025,
        normalized_c2_target=4440.0,
    )

    assert result.closed
    assert result.direct_two_high_increment_upper < 1e-15
    assert result.first_high_mass_increment_upper < 1e-15
    assert result.second_high_mass_increment_upper < 1e-15
    assert result.mass_susceptibility_increment_upper < 1e-15
    assert result.transport.closed
    assert result.cell_p16_p18_c2_enclosed
    assert not result.full_p2468_ball_enclosed
