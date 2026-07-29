"""Directed certificate for the complete full-sphere high-response tail."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_interaction_tail import (
    chapter6_onsager_weighted_tail_bound,
)
from chromonic.chapter6_wlc_arb_block_jet import _load_flint


@dataclass(frozen=True)
class Chapter5WLCFullSphereHighTailCertificate:
    """Nonrotational continuum separation after summing every high shell."""

    molecular_density: float
    minimum_high_degree: int
    retained_separation_lower_bound: float
    normalized_grand_response_upper: float
    binary64_onsager_weighted_tail_upper: float
    onsager_weighted_tail_upper: float
    physical_shell_tail_upper: float
    high_response_trace_upper: float
    nonrotational_continuum_separation_lower_bound: float
    continuum_source_enclosed: bool
    response_majorant_enclosed: bool
    full_sphere_insertion_enclosed: bool
    full_sphere_generator_comparison_enclosed: bool
    fixed_mass_positivity_enclosed: bool
    onsager_tail_enclosed: bool
    arb_onsager_recurrence_enclosed: bool
    directed_arithmetic_enclosed: bool
    continuum_high_tail_enclosed: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.molecular_density > 0.0
            and self.minimum_high_degree >= 4
            and self.minimum_high_degree % 2 == 0
            and self.retained_separation_lower_bound > 0.0
            and self.normalized_grand_response_upper >= 0.0
            and self.binary64_onsager_weighted_tail_upper > 0.0
            and self.onsager_weighted_tail_upper > 0.0
            and self.physical_shell_tail_upper > 0.0
            and self.high_response_trace_upper >= 0.0
            and self.nonrotational_continuum_separation_lower_bound > 0.0
            and self.continuum_source_enclosed
            and self.response_majorant_enclosed
            and self.full_sphere_insertion_enclosed
            and self.full_sphere_generator_comparison_enclosed
            and self.fixed_mass_positivity_enclosed
            and self.onsager_tail_enclosed
            and self.arb_onsager_recurrence_enclosed
            and self.directed_arithmetic_enclosed
            and self.continuum_high_tail_enclosed
            and not self.continuum_goldstone_quotient
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_full_sphere_high_tail_certificate_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _proof_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


def _arb_onsager_weighted_tail_upper(
    *,
    maximum_degree: int,
    terminal_degree: int,
    precision_bits: int = 192,
) -> tuple[float, bool]:
    """Enclose the exact even-degree recurrence plus analytic remainder."""

    arb, _, context = _load_flint()
    previous = context.prec
    try:
        context.prec = precision_bits
        magnitude = arb.pi() / 32  # -kappa_2
        partial = arb(0)
        terminal_index = terminal_degree // 2
        for index in range(1, terminal_index + 1):
            degree = 2 * index
            if degree > maximum_degree:
                partial += arb(2 * degree + 1) * magnitude
            ratio = (
                arb((2 * index - 1) * (2 * index + 1))
                / arb(4 * (index + 1) * (index + 2))
            )
            magnitude *= ratio
        terminal = arb(terminal_degree)
        analytic_remainder = (
            arb(1) / terminal
            + arb(1) / (4 * terminal * terminal)
        )
        total = partial + analytic_remainder
        upper = math.nextafter(float(total.upper()), math.inf)
        closed = bool(
            total.is_finite()
            and partial.is_finite()
            and analytic_remainder.is_finite()
            and float(total.lower()) > 0.0
            and math.isfinite(upper)
        )
    finally:
        context.prec = previous
    return upper, closed


def certify_chapter5_wlc_full_sphere_high_tail(
    *,
    molecular_density: float,
    minimum_high_degree: int,
    retained_separation_lower_bound: float,
    normalized_grand_response_upper: float,
    continuum_source_enclosed: bool,
    response_majorant_enclosed: bool,
    full_sphere_insertion_enclosed: bool,
    full_sphere_generator_comparison_enclosed: bool,
    fixed_mass_positivity_enclosed: bool,
    terminal_degree: int = 4096,
) -> Chapter5WLCFullSphereHighTailCertificate:
    """Combine a uniform response majorant with the exact Onsager shell tail."""

    density = _positive_real(molecular_density, "molecular_density")
    separation = _positive_real(
        retained_separation_lower_bound,
        "retained_separation_lower_bound",
    )
    response = _nonnegative_real(
        normalized_grand_response_upper,
        "normalized_grand_response_upper",
    )
    if (
        isinstance(minimum_high_degree, (bool, np.bool_))
        or not isinstance(minimum_high_degree, Integral)
    ):
        raise TypeError("minimum_high_degree must be an even integer")
    minimum = int(minimum_high_degree)
    if minimum < 4 or minimum % 2:
        raise ValueError("minimum_high_degree must be an even integer at least 4")
    source_closed = _proof_flag(
        continuum_source_enclosed,
        "continuum_source_enclosed",
    )
    response_closed = _proof_flag(
        response_majorant_enclosed,
        "response_majorant_enclosed",
    )
    insertion_closed = _proof_flag(
        full_sphere_insertion_enclosed,
        "full_sphere_insertion_enclosed",
    )
    generator_closed = _proof_flag(
        full_sphere_generator_comparison_enclosed,
        "full_sphere_generator_comparison_enclosed",
    )
    positivity_closed = _proof_flag(
        fixed_mass_positivity_enclosed,
        "fixed_mass_positivity_enclosed",
    )

    tail = chapter6_onsager_weighted_tail_bound(
        minimum - 2,
        terminal_degree=terminal_degree,
    )
    tail_upper, arb_tail_closed = _arb_onsager_weighted_tail_upper(
        maximum_degree=minimum - 2,
        terminal_degree=terminal_degree,
    )
    with localcontext() as context:
        context.prec = 50
        context.rounding = ROUND_CEILING
        density_decimal = Decimal.from_float(density)
        tail_decimal = Decimal.from_float(tail_upper)
        response_decimal = Decimal.from_float(response)
        physical_decimal = Decimal(2) * density_decimal * tail_decimal
        trace_decimal = response_decimal * physical_decimal
        physical_upper = math.nextafter(float(physical_decimal), math.inf)
        trace_upper = math.nextafter(float(trace_decimal), math.inf)
        context.rounding = ROUND_FLOOR
        lower_decimal = (
            Decimal.from_float(separation)
            - Decimal.from_float(trace_upper)
        )
        separation_lower = math.nextafter(float(lower_decimal), -math.inf)

    directed = bool(
        math.isfinite(physical_upper)
        and physical_upper > 0.0
        and math.isfinite(trace_upper)
        and trace_upper >= 0.0
        and math.isfinite(separation_lower)
    )
    high_tail = bool(
        source_closed
        and response_closed
        and insertion_closed
        and generator_closed
        and positivity_closed
        and tail.closed
        and arb_tail_closed
        and directed
        and separation_lower > 0.0
    )
    return Chapter5WLCFullSphereHighTailCertificate(
        molecular_density=density,
        minimum_high_degree=minimum,
        retained_separation_lower_bound=separation,
        normalized_grand_response_upper=response,
        binary64_onsager_weighted_tail_upper=(
            tail.recurrence_tail_upper_bound
        ),
        onsager_weighted_tail_upper=tail_upper,
        physical_shell_tail_upper=physical_upper,
        high_response_trace_upper=trace_upper,
        nonrotational_continuum_separation_lower_bound=separation_lower,
        continuum_source_enclosed=source_closed,
        response_majorant_enclosed=response_closed,
        full_sphere_insertion_enclosed=insertion_closed,
        full_sphere_generator_comparison_enclosed=generator_closed,
        fixed_mass_positivity_enclosed=positivity_closed,
        onsager_tail_enclosed=bool(tail.closed and arb_tail_closed),
        arb_onsager_recurrence_enclosed=arb_tail_closed,
        directed_arithmetic_enclosed=directed,
        continuum_high_tail_enclosed=high_tail,
        continuum_goldstone_quotient=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_full_sphere_high_tail_certificate_closed"
            if high_tail
            else "chapter5_wlc_full_sphere_high_tail_certificate_open"
        ),
    )
