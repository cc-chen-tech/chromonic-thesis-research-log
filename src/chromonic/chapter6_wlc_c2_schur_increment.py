"""Direct cellwise Schur-quartet transport for Chapter 6 P16/P18 C2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    Chapter6SymmetricQuadraticFrame,
)
from chromonic.chapter6_wlc_c2_neumann_transport import (
    Chapter6C2SchurTransport,
    evaluate_chapter6_c2_schur_transport,
)
from chromonic.chapter6_wlc_c2_source_schur_jets import (
    Chapter6ArbScalarSecondJetNorm,
    evaluate_chapter6_arb_scalar_second_jet_norm,
)


@dataclass(frozen=True)
class Chapter6ArbC2SchurQuartetIncrement:
    """One cell transported by separate ``X,Y,Z,S`` interval jets."""

    direction_count: int
    jet_radius: float
    source_direct_two_high: Chapter6ArbScalarSecondJetNorm
    source_first_high_mass: Chapter6ArbScalarSecondJetNorm
    source_second_high_mass: Chapter6ArbScalarSecondJetNorm
    source_mass_susceptibility_inverse: Chapter6ArbScalarSecondJetNorm
    source_fixed_mass_two_high: Chapter6ArbScalarSecondJetNorm
    direct_two_high_increment_upper: float
    first_high_mass_increment_upper: float
    second_high_mass_increment_upper: float
    mass_susceptibility_increment_upper: float
    transport: Chapter6C2SchurTransport
    source_schur_quartet_enclosed: bool
    cell_schur_quartet_increment_enclosed: bool
    cell_p16_p18_c2_enclosed: bool
    full_p2468_ball_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_count == 10
            and self.source_schur_quartet_enclosed
            and self.cell_schur_quartet_increment_enclosed
            and self.transport.closed
            and self.cell_p16_p18_c2_enclosed
            and not self.full_p2468_ball_enclosed
            and not self.uniform_all_degree_c2_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_c2_schur_quartet_increment_closed"
        )


def _series(
    jets: tuple[Any, ...],
    attribute: str,
) -> tuple[Any, ...]:
    return tuple(getattr(jet, attribute) for jet in jets)


def evaluate_chapter6_arb_c2_schur_quartet_increment(
    *,
    source_directional_jets: Sequence[Any],
    cell_directional_jets: Sequence[Any],
    frame: Chapter6SymmetricQuadraticFrame,
    jet_radius: float,
    high_generator_product_lower: float,
    normalized_c2_target: float,
) -> Chapter6ArbC2SchurQuartetIncrement:
    """Transport one cell after retaining the four Schur scalar jets."""

    source = tuple(source_directional_jets)
    cell = tuple(cell_directional_jets)
    if (
        len(source) != frame.component_count
        or len(cell) != frame.component_count
    ):
        raise ValueError("source and cell jets must match the quadratic frame")
    if any(not getattr(jet, "closed", False) for jet in (*source, *cell)):
        raise ValueError("every source and cell directional jet must be closed")

    def source_norm(
        attribute: str,
        *,
        invert: bool = False,
    ) -> Chapter6ArbScalarSecondJetNorm:
        return evaluate_chapter6_arb_scalar_second_jet_norm(
            _series(source, attribute),
            frame=frame,
            jet_radius=jet_radius,
            invert_series=invert,
        )

    def increment(attribute: str) -> Chapter6ArbScalarSecondJetNorm:
        return evaluate_chapter6_arb_scalar_second_jet_norm(
            _series(cell, attribute),
            frame=frame,
            jet_radius=jet_radius,
            reference_directional_series=_series(source, attribute),
        )

    source_direct = source_norm("direct_two_high_series")
    source_first = source_norm("first_high_mass_series")
    source_second = source_norm("second_high_mass_series")
    source_inverse = source_norm(
        "mass_susceptibility_series",
        invert=True,
    )
    source_fixed = source_norm("fixed_mass_two_high_series")
    delta_direct = increment("direct_two_high_series")
    delta_first = increment("first_high_mass_series")
    delta_second = increment("second_high_mass_series")
    delta_susceptibility = increment("mass_susceptibility_series")
    source_closed = all(
        value.closed
        for value in (
            source_direct,
            source_first,
            source_second,
            source_inverse,
            source_fixed,
        )
    )
    increment_closed = all(
        value.closed
        for value in (
            delta_direct,
            delta_first,
            delta_second,
            delta_susceptibility,
        )
    )
    transport = evaluate_chapter6_c2_schur_transport(
        jet_radius=jet_radius,
        source_fixed_slot_frobenius_upper=(
            source_fixed.hessian_frobenius_upper
        ),
        high_generator_product_lower=high_generator_product_lower,
        normalized_c2_target=normalized_c2_target,
        source_first_high_mass_jet_norm=source_first.jet_norm_upper,
        source_second_high_mass_jet_norm=source_second.jet_norm_upper,
        source_mass_susceptibility_inverse_jet_norm=(
            source_inverse.jet_norm_upper
        ),
        direct_two_high_increment_upper=delta_direct.jet_norm_upper,
        first_high_mass_increment_upper=delta_first.jet_norm_upper,
        second_high_mass_increment_upper=delta_second.jet_norm_upper,
        mass_susceptibility_increment_upper=(
            delta_susceptibility.jet_norm_upper
        ),
    )
    enclosed = bool(source_closed and increment_closed and transport.closed)
    return Chapter6ArbC2SchurQuartetIncrement(
        direction_count=frame.component_count,
        jet_radius=float(jet_radius),
        source_direct_two_high=source_direct,
        source_first_high_mass=source_first,
        source_second_high_mass=source_second,
        source_mass_susceptibility_inverse=source_inverse,
        source_fixed_mass_two_high=source_fixed,
        direct_two_high_increment_upper=delta_direct.jet_norm_upper,
        first_high_mass_increment_upper=delta_first.jet_norm_upper,
        second_high_mass_increment_upper=delta_second.jet_norm_upper,
        mass_susceptibility_increment_upper=(
            delta_susceptibility.jet_norm_upper
        ),
        transport=transport,
        source_schur_quartet_enclosed=source_closed,
        cell_schur_quartet_increment_enclosed=increment_closed,
        cell_p16_p18_c2_enclosed=enclosed,
        full_p2468_ball_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_c2_schur_quartet_increment_closed"
            if enclosed
            else "chapter6_arb_c2_schur_quartet_increment_open"
        ),
    )
