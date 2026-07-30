"""Exact Arb reconstruction of symmetric quadratic tensors."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from numbers import Integral
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    _arb_rational,
    _fraction_inverse,
    _fraction_rank,
    _outward_float_upper,
)


@dataclass(frozen=True)
class Chapter6SymmetricQuadraticFrame:
    dimension: int
    component_count: int
    multi_indices: tuple[tuple[int, ...], ...]
    directions: tuple[tuple[int, ...], ...]
    evaluation_matrix: tuple[tuple[Fraction, ...], ...]
    reconstruction_inverse: tuple[tuple[Fraction, ...], ...]
    exact_frame_certified: bool


@dataclass(frozen=True)
class Chapter6ArbSymmetricQuadraticTensorND:
    dimension: int
    component_count: int
    frame: Chapter6SymmetricQuadraticFrame
    normalized_directional_balls: tuple[Any, ...]
    homogeneous_directional_balls: tuple[Any, ...]
    component_balls: Mapping[tuple[int, ...], Any]
    frobenius_norm_upper_bound: float
    exact_frame_certified: bool
    symmetric_quadratic_tensor_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_frame_certified
            and self.symmetric_quadratic_tensor_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_symmetric_quadratic_tensor_nd_enclosed"
        )


def _quadratic_multi_indices(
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

    return compositions(2, dimension)


def _quadratic_evaluation_row(
    direction: tuple[int, ...],
    multi_indices: tuple[tuple[int, ...], ...],
) -> tuple[Fraction, ...]:
    return tuple(
        Fraction(
            math.factorial(2),
            math.prod(math.factorial(value) for value in alpha),
        )
        * math.prod(
            coordinate**power
            for coordinate, power in zip(direction, alpha)
        )
        for alpha in multi_indices
    )


@lru_cache(maxsize=None)
def chapter6_axis_pair_quadratic_frame(
    dimension: int,
) -> Chapter6SymmetricQuadraticFrame:
    """Return the exact axes-and-pair-sums frame in any dimension."""

    if isinstance(dimension, bool) or not isinstance(dimension, Integral):
        raise TypeError("dimension must be a positive integer")
    width = int(dimension)
    if width <= 0:
        raise ValueError("dimension must be a positive integer")
    multi_indices = _quadratic_multi_indices(width)
    directions = []
    for axis in range(width):
        direction = [0] * width
        direction[axis] = 1
        directions.append(tuple(direction))
    for first in range(width):
        for second in range(first + 1, width):
            direction = [0] * width
            direction[first] = 1
            direction[second] = 1
            directions.append(tuple(direction))
    direction_tuple = tuple(directions)
    component_count = math.comb(width + 1, 2)
    evaluation = tuple(
        _quadratic_evaluation_row(direction, multi_indices)
        for direction in direction_tuple
    )
    inverse = _fraction_inverse(evaluation)
    exact = bool(
        len(direction_tuple) == component_count
        and all(
            sum(
                inverse[row][inner] * evaluation[inner][column]
                for inner in range(component_count)
            )
            == Fraction(int(row == column))
            for row in range(component_count)
            for column in range(component_count)
        )
    )
    return Chapter6SymmetricQuadraticFrame(
        dimension=width,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=direction_tuple,
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=exact,
    )


@lru_cache(maxsize=1)
def chapter6_p2468_anchored_quadratic_frame(
) -> Chapter6SymmetricQuadraticFrame:
    """Select an exact quadratic frame from checked P2468 common paths."""

    dimension = 4
    multi_indices = _quadratic_multi_indices(dimension)
    component_count = math.comb(dimension + 1, 2)
    candidates = chapter6_p2468_anchored_cubic_frame().directions
    selected_directions = []
    selected_rows = []
    rank = 0
    for direction in candidates:
        row = _quadratic_evaluation_row(direction, multi_indices)
        candidate_rank = _fraction_rank((*selected_rows, row))
        if candidate_rank > rank:
            selected_directions.append(direction)
            selected_rows.append(row)
            rank = candidate_rank
            if rank == component_count:
                break
    if rank != component_count:
        raise RuntimeError(
            "anchored P2468 common paths do not span the quadratic tensor"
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
    return Chapter6SymmetricQuadraticFrame(
        dimension=dimension,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=tuple(selected_directions),
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=exact,
    )


def evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
    directional_balls: Sequence[Any],
    *,
    frame: Chapter6SymmetricQuadraticFrame,
) -> Chapter6ArbSymmetricQuadraticTensorND:
    """Reconstruct a symmetric quadratic tensor from normalized directions."""

    if not isinstance(frame, Chapter6SymmetricQuadraticFrame):
        raise TypeError("frame must be a Chapter6SymmetricQuadraticFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    values = tuple(directional_balls)
    if len(values) != frame.component_count:
        raise ValueError(
            "directional_balls must match the quadratic frame component count"
        )
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in values
    ):
        raise ValueError("every directional value must be a finite Arb ball")

    arb, _, _ = _load_flint()
    homogeneous = tuple(
        value * sum(entry * entry for entry in direction)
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
                "quadratic tensor reconstruction produced a nonfinite ball"
            )
        components[alpha] = component

    frobenius_squared = arb(0)
    for alpha, component in components.items():
        multiplicity = math.factorial(2) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        component_upper = arb(abs(component).upper())
        frobenius_squared += multiplicity * component_upper**2
    frobenius = _outward_float_upper(frobenius_squared.sqrt())
    enclosed = bool(
        frame.exact_frame_certified
        and len(components) == frame.component_count
        and all(value.is_finite() for value in components.values())
        and math.isfinite(frobenius)
        and frobenius >= 0.0
    )
    return Chapter6ArbSymmetricQuadraticTensorND(
        dimension=frame.dimension,
        component_count=frame.component_count,
        frame=frame,
        normalized_directional_balls=values,
        homogeneous_directional_balls=homogeneous,
        component_balls=MappingProxyType(components),
        frobenius_norm_upper_bound=frobenius,
        exact_frame_certified=frame.exact_frame_certified,
        symmetric_quadratic_tensor_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_symmetric_quadratic_tensor_nd_enclosed"
            if enclosed
            else "chapter6_arb_symmetric_quadratic_tensor_nd_not_enclosed"
        ),
    )
