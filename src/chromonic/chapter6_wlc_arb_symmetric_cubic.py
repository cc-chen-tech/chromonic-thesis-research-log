"""Exact Arb reconstruction of symmetric cubic tensors."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import itertools
import math
from numbers import Integral
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    _arb_rational,
    _fraction_inverse,
    _fraction_rank,
    chapter6_p2468_anchored_fourth_frame,
)


@dataclass(frozen=True)
class Chapter6SymmetricCubicFrame:
    """Minimal exact directional frame for a symmetric cubic tensor."""

    dimension: int
    component_count: int
    multi_indices: tuple[tuple[int, ...], ...]
    directions: tuple[tuple[int, ...], ...]
    evaluation_matrix: tuple[tuple[Fraction, ...], ...]
    reconstruction_inverse: tuple[tuple[Fraction, ...], ...]
    exact_frame_certified: bool


@dataclass(frozen=True)
class Chapter6ArbSymmetricCubicTensorND:
    """Arb enclosure of every independent symmetric cubic component."""

    dimension: int
    component_count: int
    frame: Chapter6SymmetricCubicFrame
    normalized_directional_balls: tuple[Any, ...]
    homogeneous_directional_balls: tuple[Any, ...]
    component_balls: Mapping[tuple[int, ...], Any]
    frobenius_norm_upper_bound: float
    exact_frame_certified: bool
    symmetric_cubic_tensor_enclosed: bool
    one_high_fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_frame_certified
            and self.symmetric_cubic_tensor_enclosed
            and not self.one_high_fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_symmetric_cubic_tensor_nd_enclosed"
        )


def _cubic_multi_indices(
    dimension: int,
) -> tuple[tuple[int, ...], ...]:
    def compositions(
        total: int,
        width: int,
    ) -> tuple[tuple[int, ...], ...]:
        if width == 1:
            return ((total,),)
        return tuple(
            (first, *tail)
            for first in range(total + 1)
            for tail in compositions(total - first, width - 1)
        )

    return compositions(3, dimension)


def _cubic_evaluation_row(
    direction: tuple[int, ...],
    multi_indices: tuple[tuple[int, ...], ...],
) -> tuple[Fraction, ...]:
    return tuple(
        Fraction(
            math.factorial(3),
            math.prod(math.factorial(value) for value in alpha),
        )
        * math.prod(
            coordinate**power
            for coordinate, power in zip(direction, alpha)
        )
        for alpha in multi_indices
    )


@lru_cache(maxsize=6)
def chapter6_symmetric_cubic_frame(
    dimension: int,
) -> Chapter6SymmetricCubicFrame:
    """Construct a minimal exact cubic frame in dimensions one through six."""

    if isinstance(dimension, bool) or not isinstance(dimension, Integral):
        raise TypeError("dimension must be an integer between one and six")
    value = int(dimension)
    if value < 1 or value > 6:
        raise ValueError("dimension must be between one and six")
    multi_indices = _cubic_multi_indices(value)
    component_count = math.comb(value + 2, 3)
    if len(multi_indices) != component_count:
        raise RuntimeError("cubic multi-index count is inconsistent")

    if value > 4:
        directions = multi_indices
        evaluation = tuple(
            _cubic_evaluation_row(direction, multi_indices)
            for direction in directions
        )
    else:
        candidates = []
        for direction in itertools.product(range(-2, 3), repeat=value):
            if not any(direction):
                continue
            first_nonzero = next(entry for entry in direction if entry)
            if first_nonzero < 0:
                continue
            candidates.append(direction)
        candidates.sort(
            key=lambda direction: (
                sum(entry != 0 for entry in direction),
                max(abs(entry) for entry in direction),
                sum(abs(entry) for entry in direction),
                direction,
            )
        )
        selected_directions = []
        selected_rows = []
        rank = 0
        for direction in candidates:
            row = _cubic_evaluation_row(direction, multi_indices)
            candidate_rank = _fraction_rank((*selected_rows, row))
            if candidate_rank > rank:
                selected_directions.append(direction)
                selected_rows.append(row)
                rank = candidate_rank
                if rank == component_count:
                    break
        if rank != component_count:
            raise RuntimeError(
                "could not construct a full cubic-tensor frame"
            )
        directions = tuple(selected_directions)
        evaluation = tuple(selected_rows)

    inverse = _fraction_inverse(evaluation)
    exact = bool(
        all(
            sum(
                inverse[row][inner] * evaluation[inner][column]
                for inner in range(component_count)
            )
            == Fraction(int(row == column))
            for row in range(component_count)
            for column in range(component_count)
        )
    )
    return Chapter6SymmetricCubicFrame(
        dimension=value,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=tuple(directions),
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=exact,
    )


@lru_cache(maxsize=1)
def chapter6_p2468_anchored_cubic_frame() -> Chapter6SymmetricCubicFrame:
    """Select an exact cubic frame from the checked P2468 fourth directions."""

    dimension = 4
    multi_indices = _cubic_multi_indices(dimension)
    component_count = math.comb(dimension + 2, 3)
    candidates = chapter6_p2468_anchored_fourth_frame().directions
    selected_directions = []
    selected_rows = []
    rank = 0
    for direction in candidates:
        row = _cubic_evaluation_row(direction, multi_indices)
        candidate_rank = _fraction_rank((*selected_rows, row))
        if candidate_rank > rank:
            selected_directions.append(direction)
            selected_rows.append(row)
            rank = candidate_rank
            if rank == component_count:
                break
    if rank != component_count:
        raise RuntimeError(
            "anchored P2468 fourth frame does not span the cubic tensor"
        )
    evaluation = tuple(selected_rows)
    inverse = _fraction_inverse(evaluation)
    exact = bool(
        all(
            sum(
                inverse[row][inner] * evaluation[inner][column]
                for inner in range(component_count)
            )
            == Fraction(int(row == column))
            for row in range(component_count)
            for column in range(component_count)
        )
    )
    return Chapter6SymmetricCubicFrame(
        dimension=dimension,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=tuple(selected_directions),
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=exact,
    )


def evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
    directional_balls: Sequence[Any],
    *,
    dimension: int | None = None,
    frame: Chapter6SymmetricCubicFrame | None = None,
) -> Chapter6ArbSymmetricCubicTensorND:
    """Reconstruct a symmetric cubic tensor from normalized directions."""

    if frame is None:
        if dimension is None:
            raise ValueError("dimension or frame must be supplied")
        frame = chapter6_symmetric_cubic_frame(dimension)
    elif not isinstance(frame, Chapter6SymmetricCubicFrame):
        raise TypeError("frame must be a Chapter6SymmetricCubicFrame")
    elif dimension is not None and int(dimension) != frame.dimension:
        raise ValueError("dimension and frame must agree")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    values = tuple(directional_balls)
    if len(values) != frame.component_count:
        raise ValueError(
            "directional_balls must match the minimal frame component count"
        )
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in values
    ):
        raise ValueError("every directional value must be a finite Arb ball")

    arb, _, _ = _load_flint()
    homogeneous = tuple(
        value
        * arb(sum(entry * entry for entry in direction)).sqrt() ** 3
        for value, direction in zip(values, frame.directions)
    )
    components: dict[tuple[int, ...], Any] = {}
    for alpha, inverse_row in zip(
        frame.multi_indices,
        frame.reconstruction_inverse,
    ):
        component = arb(0)
        for coefficient, directional in zip(inverse_row, homogeneous):
            if coefficient.numerator:
                component += (
                    _arb_rational(
                        coefficient.numerator,
                        coefficient.denominator,
                        arb,
                    )
                    * directional
                )
        if not component.is_finite():
            raise RuntimeError(
                "cubic tensor reconstruction produced a nonfinite ball"
            )
        components[alpha] = component

    frobenius_squared = arb(0)
    for alpha, component in components.items():
        multiplicity = math.factorial(3) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        component_upper = arb(abs(component).upper())
        frobenius_squared += multiplicity * component_upper**2
    frobenius = math.nextafter(
        float(frobenius_squared.sqrt().upper()),
        math.inf,
    )
    enclosed = bool(
        frame.exact_frame_certified
        and all(value.is_finite() for value in homogeneous)
        and all(value.is_finite() for value in components.values())
        and math.isfinite(frobenius)
    )
    return Chapter6ArbSymmetricCubicTensorND(
        dimension=frame.dimension,
        component_count=frame.component_count,
        frame=frame,
        normalized_directional_balls=values,
        homogeneous_directional_balls=homogeneous,
        component_balls=MappingProxyType(components),
        frobenius_norm_upper_bound=frobenius,
        exact_frame_certified=frame.exact_frame_certified,
        symmetric_cubic_tensor_enclosed=enclosed,
        one_high_fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_symmetric_cubic_tensor_nd_enclosed"
            if enclosed
            else "chapter6_arb_symmetric_cubic_tensor_nd_not_enclosed"
        ),
    )
