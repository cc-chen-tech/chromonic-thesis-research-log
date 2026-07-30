"""Factorized Hilbert-space envelopes for Chapter 6 multihigh sectors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Mapping


@dataclass(frozen=True)
class Chapter6MultiHighNormalizedTarget:
    high_multiplicity: int
    symmetric_slot_count: int
    high_generator_square_sum_upper: float
    mixed_fourth_target: float
    normalized_sector_factor_upper: float
    maximum_normalized_response_constant: float
    orthogonal_high_degree_product_sum_enclosed: bool
    onsager_high_square_tail_enclosed: bool
    normalized_target_reduction_closed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.orthogonal_high_degree_product_sum_enclosed
            and self.onsager_high_square_tail_enclosed
            and self.normalized_target_reduction_closed
            and self.maximum_normalized_response_constant > 0.0
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_multihigh_normalized_target_closed"
        )


@dataclass(frozen=True)
class Chapter6MultiHighFactorizedSector:
    target: Chapter6MultiHighNormalizedTarget
    normalized_fixed_slot_response_constant: float
    sector_frobenius_upper: float
    target_margin_factor: float
    normalized_comparison_enclosed: bool
    sector_budget_positive: bool
    factorized_multihigh_sector_certified: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.target.closed
            and self.normalized_comparison_enclosed
            and self.sector_budget_positive
            and self.factorized_multihigh_sector_certified
            and self.sector_frobenius_upper
            < self.target.mixed_fourth_target
            and not self.full_p2468_ball_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_multihigh_factorized_sector_closed"
        )


@dataclass(frozen=True)
class Chapter6P10SplitMultiHighBudget:
    high_multiplicity: int
    low_slot_count: int
    p10_generator_square: float
    tail_generator_square_sum_upper: float
    tail_normalized_response_constant: float
    p10_block_normalized_response_constants: tuple[float, ...]
    block_slot_multiplicities: tuple[int, ...]
    block_sector_frobenius_uppers: tuple[float, ...]
    combined_sector_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    tail_sector_enclosed: bool
    every_p10_block_enclosed: bool
    orthogonal_degree_partition_enclosed: bool
    combined_sector_budget_positive: bool
    p10_split_multihigh_sector_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.tail_sector_enclosed
            and self.every_p10_block_enclosed
            and self.orthogonal_degree_partition_enclosed
            and self.combined_sector_budget_positive
            and self.p10_split_multihigh_sector_enclosed
            and self.combined_sector_frobenius_upper
            < self.mixed_fourth_target
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_p10_split_multihigh_sector_enclosed"
        )


@dataclass(frozen=True)
class Chapter6TwoHighFixedSlotBlock:
    low_dimension: int
    common_high_axis: int
    selected_component_count: int
    fixed_slot_frobenius_upper: float
    exact_high_multiplicity_selected: bool
    low_pair_multiplicity_enclosed: bool
    fixed_slot_block_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_high_multiplicity_selected
            and self.low_pair_multiplicity_enclosed
            and self.fixed_slot_block_enclosed
            and self.fixed_slot_frobenius_upper >= 0.0
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_two_high_fixed_slot_block_enclosed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def evaluate_chapter6_two_high_fixed_slot_block(
    *,
    component_absolute_uppers: Mapping[tuple[int, ...], float],
    common_high_axis: int,
) -> Chapter6TwoHighFixedSlotBlock:
    """Extract ``T(h_l,h_m,.,.)`` from a one-high cubic tensor.

    The first high argument is the distinguished slot used by the correlated
    one-high identity.  In the reconstructed cubic tensor, the second high
    argument must occur exactly once.  The remaining two arguments are low
    modes, so their ordered-pair Frobenius multiplicity is

    ``2! / product_i alpha_i!``.
    """

    if not isinstance(component_absolute_uppers, Mapping):
        raise TypeError("component_absolute_uppers must be a mapping")
    if (
        isinstance(common_high_axis, bool)
        or not isinstance(common_high_axis, Integral)
    ):
        raise TypeError("common_high_axis must be an integer")
    axis = int(common_high_axis)
    if axis < 1:
        raise ValueError("common_high_axis must follow at least one low axis")

    squared = 0.0
    selected = 0
    dimension = axis + 1
    for raw_alpha, raw_upper in component_absolute_uppers.items():
        try:
            alpha = tuple(raw_alpha)
        except TypeError as error:
            raise TypeError("every component index must be a tuple") from error
        if len(alpha) != dimension:
            raise ValueError("every component index must match the common frame")
        if any(
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or int(value) < 0
            for value in alpha
        ):
            raise TypeError(
                "every component index must contain nonnegative integers"
            )
        alpha = tuple(int(value) for value in alpha)
        if sum(alpha) != 3:
            raise ValueError("every component multi-index must sum to three")
        if isinstance(raw_upper, bool) or not isinstance(raw_upper, Real):
            raise TypeError("component upper bounds must be real scalars")
        upper = float(raw_upper)
        if not math.isfinite(upper) or upper < 0.0:
            raise ValueError(
                "component upper bounds must be finite and nonnegative"
            )
        if alpha[axis] != 1:
            continue
        low_alpha = alpha[:axis]
        if sum(low_alpha) != 2:
            continue
        multiplicity = math.factorial(2) // math.prod(
            math.factorial(value) for value in low_alpha
        )
        squared = math.nextafter(
            squared + multiplicity * upper * upper,
            math.inf,
        )
        selected += 1

    frobenius = (
        math.nextafter(math.sqrt(squared), math.inf)
        if squared > 0.0
        else 0.0
    )
    enclosed = bool(
        selected > 0 and math.isfinite(frobenius) and frobenius >= 0.0
    )
    return Chapter6TwoHighFixedSlotBlock(
        low_dimension=axis,
        common_high_axis=axis,
        selected_component_count=selected,
        fixed_slot_frobenius_upper=frobenius,
        exact_high_multiplicity_selected=True,
        low_pair_multiplicity_enclosed=True,
        fixed_slot_block_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_two_high_fixed_slot_block_enclosed"
            if enclosed
            else "chapter6_two_high_fixed_slot_block_open"
        ),
    )


def _high_multiplicity(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("high_multiplicity must be an integer from two to four")
    multiplicity = int(value)
    if multiplicity not in (2, 3, 4):
        raise ValueError("high_multiplicity must be an integer from two to four")
    return multiplicity


def _outward_high_power(square_sum_upper: float, multiplicity: int) -> float:
    if multiplicity == 2:
        return square_sum_upper
    if multiplicity == 3:
        root = math.nextafter(math.sqrt(square_sum_upper), math.inf)
        return math.nextafter(square_sum_upper * root, math.inf)
    return math.nextafter(square_sum_upper * square_sum_upper, math.inf)


def evaluate_chapter6_p10_split_multihigh_budget(
    *,
    high_multiplicity: int,
    p10_generator_square: float,
    tail_generator_square_sum_upper: float,
    tail_normalized_response_constant: float,
    p10_block_normalized_response_constants: object,
    mixed_fourth_target: float,
    tail_sector_enclosed: bool,
    every_p10_block_enclosed: bool,
) -> Chapter6P10SplitMultiHighBudget:
    """Combine orthogonal P10-count blocks of a C2, C3, or C4 sector.

    The fourth tensor has ``4-k`` marked low slots and ``k`` high slots.
    Splitting the high space as ``span(P10) + P12+`` makes blocks with
    different P10 counts orthogonal in Frobenius norm.  A block with ``r``
    P10 slots and ``k-r`` tail slots has ordered-slot multiplicity

    ``4! / (r! (k-r)! (4-k)!)``.
    """

    multiplicity = _high_multiplicity(high_multiplicity)
    if multiplicity not in (2, 3, 4):
        raise ValueError("high_multiplicity must be two, three, or four")
    p10_square = _positive_real(
        p10_generator_square,
        "p10_generator_square",
    )
    tail_square = _positive_real(
        tail_generator_square_sum_upper,
        "tail_generator_square_sum_upper",
    )
    tail_constant = _positive_real(
        tail_normalized_response_constant,
        "tail_normalized_response_constant",
    )
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")
    try:
        p10_constants = tuple(p10_block_normalized_response_constants)
    except TypeError as error:
        raise TypeError(
            "p10_block_normalized_response_constants must be a sequence"
        ) from error
    if len(p10_constants) != multiplicity:
        raise ValueError(
            "p10_block_normalized_response_constants must contain one "
            "constant for every P10 count"
        )
    constants = (
        tail_constant,
        *tuple(
            _positive_real(
                value,
                f"p10_block_normalized_response_constants[{index}]",
            )
            for index, value in enumerate(p10_constants)
        ),
    )
    for value, name in (
        (tail_sector_enclosed, "tail_sector_enclosed"),
        (every_p10_block_enclosed, "every_p10_block_enclosed"),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")

    low_slots = 4 - multiplicity
    slot_multiplicities = tuple(
        math.factorial(4)
        // (
            math.factorial(p10_count)
            * math.factorial(multiplicity - p10_count)
            * math.factorial(low_slots)
        )
        for p10_count in range(multiplicity + 1)
    )
    sectors = []
    for p10_count, (slot_count, constant) in enumerate(
        zip(slot_multiplicities, constants)
    ):
        tail_count = multiplicity - p10_count
        amplitude = (
            p10_square ** (0.5 * p10_count)
            * tail_square ** (0.5 * tail_count)
        )
        sector = math.nextafter(
            math.sqrt(float(slot_count)) * amplitude * constant,
            math.inf,
        )
        sectors.append(sector)
    combined = math.nextafter(
        math.sqrt(math.fsum(value * value for value in sectors)),
        math.inf,
    )
    budget = bool(combined < target)
    enclosed = bool(
        tail_sector_enclosed
        and every_p10_block_enclosed
        and budget
    )
    return Chapter6P10SplitMultiHighBudget(
        high_multiplicity=multiplicity,
        low_slot_count=low_slots,
        p10_generator_square=p10_square,
        tail_generator_square_sum_upper=tail_square,
        tail_normalized_response_constant=tail_constant,
        p10_block_normalized_response_constants=tuple(
            float(value) for value in p10_constants
        ),
        block_slot_multiplicities=slot_multiplicities,
        block_sector_frobenius_uppers=tuple(sectors),
        combined_sector_frobenius_upper=combined,
        mixed_fourth_target=target,
        target_margin_factor=float(target / combined),
        tail_sector_enclosed=tail_sector_enclosed,
        every_p10_block_enclosed=every_p10_block_enclosed,
        orthogonal_degree_partition_enclosed=True,
        combined_sector_budget_positive=budget,
        p10_split_multihigh_sector_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_p10_split_multihigh_sector_enclosed"
            if enclosed
            else "chapter6_p10_split_multihigh_sector_open"
        ),
    )


def evaluate_chapter6_multihigh_normalized_target(
    *,
    high_multiplicity: int,
    high_generator_square_sum_upper: float,
    mixed_fourth_target: float,
    onsager_high_square_tail_enclosed: bool,
) -> Chapter6MultiHighNormalizedTarget:
    """Reduce one infinite multihigh sector to a normalized scalar constant.

    If a fixed-slot response with ``k`` high arguments obeys

    ``||T(h_l1,...,h_lk,.,...)|| <= C_k product_j h_lj``,

    orthogonality of the Legendre coordinates gives

    ``||T_k||_F <= sqrt(binomial(4,k)) C_k Q^(k/2)``,

    where ``Q`` encloses ``sum_l h_l^2``.
    """

    multiplicity = _high_multiplicity(high_multiplicity)
    square_sum = _positive_real(
        high_generator_square_sum_upper,
        "high_generator_square_sum_upper",
    )
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")
    if not isinstance(onsager_high_square_tail_enclosed, bool):
        raise TypeError("onsager_high_square_tail_enclosed must be boolean")
    slots = math.comb(4, multiplicity)
    product_sum = _outward_high_power(square_sum, multiplicity)
    slot_root = math.nextafter(math.sqrt(float(slots)), math.inf)
    factor = math.nextafter(slot_root * product_sum, math.inf)
    maximum_constant = math.nextafter(target / factor, 0.0)
    reduction = bool(
        onsager_high_square_tail_enclosed
        and factor > 0.0
        and maximum_constant > 0.0
    )
    return Chapter6MultiHighNormalizedTarget(
        high_multiplicity=multiplicity,
        symmetric_slot_count=slots,
        high_generator_square_sum_upper=square_sum,
        mixed_fourth_target=target,
        normalized_sector_factor_upper=factor,
        maximum_normalized_response_constant=maximum_constant,
        orthogonal_high_degree_product_sum_enclosed=True,
        onsager_high_square_tail_enclosed=(
            onsager_high_square_tail_enclosed
        ),
        normalized_target_reduction_closed=reduction,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_multihigh_normalized_target_closed"
            if reduction
            else "chapter6_multihigh_normalized_target_open"
        ),
    )


def evaluate_chapter6_multihigh_factorized_sector(
    *,
    high_multiplicity: int,
    normalized_fixed_slot_response_constant: float,
    high_generator_square_sum_upper: float,
    mixed_fourth_target: float,
    normalized_comparison_enclosed: bool,
    onsager_high_square_tail_enclosed: bool,
) -> Chapter6MultiHighFactorizedSector:
    """Apply a checked normalized response constant to one high-degree sector."""

    constant = _positive_real(
        normalized_fixed_slot_response_constant,
        "normalized_fixed_slot_response_constant",
    )
    if not isinstance(normalized_comparison_enclosed, bool):
        raise TypeError("normalized_comparison_enclosed must be boolean")
    target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=high_multiplicity,
        high_generator_square_sum_upper=high_generator_square_sum_upper,
        mixed_fourth_target=mixed_fourth_target,
        onsager_high_square_tail_enclosed=(
            onsager_high_square_tail_enclosed
        ),
    )
    sector = math.nextafter(
        target.normalized_sector_factor_upper * constant,
        math.inf,
    )
    budget = bool(sector < target.mixed_fourth_target)
    certified = bool(
        target.closed and normalized_comparison_enclosed and budget
    )
    return Chapter6MultiHighFactorizedSector(
        target=target,
        normalized_fixed_slot_response_constant=constant,
        sector_frobenius_upper=sector,
        target_margin_factor=float(target.mixed_fourth_target / sector),
        normalized_comparison_enclosed=normalized_comparison_enclosed,
        sector_budget_positive=budget,
        factorized_multihigh_sector_certified=certified,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_multihigh_factorized_sector_closed"
            if certified
            else "chapter6_multihigh_factorized_sector_open"
        ),
    )
