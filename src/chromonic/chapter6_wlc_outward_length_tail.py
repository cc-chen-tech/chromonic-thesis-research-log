"""Analytic aggregate-length tail for the Chapter 6 WLC outward response."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter6WLCOutwardLengthTail:
    """Length-tail charge against the outward low-tensor variation budget."""

    spectral_decay_rate: float
    shifted_spectral_gap: float
    geometric_ratio: float
    activity_prefactor: float
    molecular_density: float
    total_interaction_embedding: float
    working_field_radius: float
    working_energy_radius: float
    length_cutoff: int
    global_second_moment: float
    global_third_moment: float
    global_fourth_moment: float
    tail_second_moment: float
    tail_third_moment: float
    tail_fourth_moment: float
    multiplier_second_derivative_bound: float
    multiplier_third_derivative_bound: float
    diagonal_fourth_derivative_tail_bound: float
    polarization_constant: float
    multilinear_fourth_derivative_tail_bound: float
    tail_tensor_variation_bound: float
    outward_tensor_variation_allowance: float
    remaining_finite_tensor_variation_allowance: float
    geometric_moment_formula_closed: bool
    length_tail_budget_positive: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.geometric_moment_formula_closed
            and self.length_tail_budget_positive
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_outward_length_tail_closed"
        )


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _moment_order(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError("order must be an integer from zero through four")
    order = int(value)
    if order < 0 or order > 4:
        raise ValueError("order must be an integer from zero through four")
    return order


def chapter6_geometric_moment_tail(
    ratio: float,
    first_length: int,
    order: int,
) -> float:
    """Evaluate ``sum_(n>=first_length) n**order ratio**n`` in closed form."""

    geometric_ratio = _positive_real(ratio, "ratio")
    if geometric_ratio >= 1.0:
        raise ValueError("ratio must be smaller than one")
    first = _positive_integer(first_length, "first_length")
    degree = _moment_order(order)
    one_minus = 1.0 - geometric_ratio
    shifted_moments = (
        1.0 / one_minus,
        geometric_ratio / one_minus**2,
        geometric_ratio * (1.0 + geometric_ratio) / one_minus**3,
        geometric_ratio
        * (1.0 + 4.0 * geometric_ratio + geometric_ratio**2)
        / one_minus**4,
        geometric_ratio
        * (
            1.0
            + 11.0 * geometric_ratio
            + 11.0 * geometric_ratio**2
            + geometric_ratio**3
        )
        / one_minus**5,
    )
    shifted = sum(
        math.comb(degree, index)
        * first ** (degree - index)
        * shifted_moments[index]
        for index in range(degree + 1)
    )
    result = float(geometric_ratio**first * shifted)
    if not math.isfinite(result):
        raise ValueError("geometric moment is not finite")
    return result


def evaluate_chapter6_wlc_outward_length_tail(
    spectral_decay_rate: float,
    activity_prefactor: float,
    molecular_density: float,
    total_interaction_embedding: float,
    working_field_radius: float,
    outward_tensor_variation_allowance: float,
    length_cutoff: int = 200,
) -> Chapter6WLCOutwardLengthTail:
    """Charge the complete ``n>length_cutoff`` tail to one tensor budget."""

    decay = _positive_real(spectral_decay_rate, "spectral_decay_rate")
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    embedding = _positive_real(
        total_interaction_embedding,
        "total_interaction_embedding",
    )
    field_radius = _positive_real(
        working_field_radius,
        "working_field_radius",
    )
    allowance = _positive_real(
        outward_tensor_variation_allowance,
        "outward_tensor_variation_allowance",
    )
    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    shifted_gap = float(decay - 2.0 * field_radius)
    if shifted_gap <= 0.0:
        raise ValueError(
            "spectral_decay_rate must exceed twice working_field_radius"
        )
    ratio = float(math.exp(-shifted_gap))
    global_second = chapter6_geometric_moment_tail(ratio, 1, 2)
    global_third = chapter6_geometric_moment_tail(ratio, 1, 3)
    global_fourth = chapter6_geometric_moment_tail(ratio, 1, 4)
    tail_first = cutoff + 1
    tail_second = chapter6_geometric_moment_tail(ratio, tail_first, 2)
    tail_third = chapter6_geometric_moment_tail(ratio, tail_first, 3)
    tail_fourth = chapter6_geometric_moment_tail(ratio, tail_first, 4)

    multiplier_second = float(
        4.0 * activity * embedding**2 * global_third / density
    )
    multiplier_third = float(
        (
            8.0 * activity * embedding**3 * global_fourth
            + 6.0
            * activity
            * embedding
            * global_third
            * multiplier_second
        )
        / density
    )
    diagonal_fourth = float(
        (
            8.0 * activity * embedding**4 * tail_fourth
            + 6.0
            * activity
            * embedding**2
            * tail_third
            * multiplier_second
            + activity
            * embedding
            * tail_second
            * multiplier_third
        )
        / density
    )
    polarization = float(4.0**4 / math.factorial(4))
    multilinear_fourth = float(polarization * diagonal_fourth)
    energy_radius = float(field_radius / embedding)
    tensor_variation = float(multilinear_fourth * energy_radius)
    remaining = float(allowance - tensor_variation)
    diagnostics = (
        ratio,
        global_second,
        global_third,
        global_fourth,
        tail_second,
        tail_third,
        tail_fourth,
        multiplier_second,
        multiplier_third,
        diagonal_fourth,
        polarization,
        multilinear_fourth,
        energy_radius,
        tensor_variation,
        remaining,
    )
    moment_formula_closed = bool(
        0.0 < ratio < 1.0
        and all(math.isfinite(value) and value > 0.0 for value in diagnostics[:-1])
        and math.isfinite(remaining)
    )
    budget_positive = bool(moment_formula_closed and remaining > 0.0)
    return Chapter6WLCOutwardLengthTail(
        spectral_decay_rate=decay,
        shifted_spectral_gap=shifted_gap,
        geometric_ratio=ratio,
        activity_prefactor=activity,
        molecular_density=density,
        total_interaction_embedding=embedding,
        working_field_radius=field_radius,
        working_energy_radius=energy_radius,
        length_cutoff=cutoff,
        global_second_moment=global_second,
        global_third_moment=global_third,
        global_fourth_moment=global_fourth,
        tail_second_moment=tail_second,
        tail_third_moment=tail_third,
        tail_fourth_moment=tail_fourth,
        multiplier_second_derivative_bound=multiplier_second,
        multiplier_third_derivative_bound=multiplier_third,
        diagonal_fourth_derivative_tail_bound=diagonal_fourth,
        polarization_constant=polarization,
        multilinear_fourth_derivative_tail_bound=multilinear_fourth,
        tail_tensor_variation_bound=tensor_variation,
        outward_tensor_variation_allowance=allowance,
        remaining_finite_tensor_variation_allowance=remaining,
        geometric_moment_formula_closed=moment_formula_closed,
        length_tail_budget_positive=budget_positive,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_outward_length_tail_closed"
            if budget_positive
            else "chapter6_wlc_outward_length_tail_not_closed"
        ),
    )
