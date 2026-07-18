"""Exact directional reconstruction of a symmetric fourth tensor in 3D."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from chromonic.chapter6_wlc_arb_block_jet import _load_flint


CHAPTER6_P246_TENSOR_DIRECTIONS = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, -1, 0),
    (1, 2, 0),
    (1, 0, 1),
    (1, 0, -1),
    (1, 0, 2),
    (0, 1, 1),
    (0, 1, -1),
    (0, 1, 2),
    (1, 1, 1),
    (1, 1, -1),
    (1, -1, 1),
)

CHAPTER6_P246_FOURTH_MULTI_INDICES = tuple(
    (a, b, 4 - a - b)
    for a in range(5)
    for b in range(5 - a)
)

# Exact inverse of the monomial evaluation matrix for the declared directions.
# Every pair is (numerator, denominator).
CHAPTER6_P246_FOURTH_RECONSTRUCTION_INVERSE = (
    ((0, 1), (0, 1), (1, 1), (0, 1), (0, 1), (0, 1), (0, 1),
     (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((0, 1), (1, 8), (-1, 2), (0, 1), (0, 1), (0, 1), (0, 1),
     (0, 1), (0, 1), (-1, 8), (-1, 24), (1, 24), (0, 1), (0, 1), (0, 1)),
    ((0, 1), (-1, 6), (-1, 6), (0, 1), (0, 1), (0, 1), (0, 1),
     (0, 1), (0, 1), (1, 12), (1, 12), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((0, 1), (-1, 8), (1, 2), (0, 1), (0, 1), (0, 1), (0, 1),
     (0, 1), (0, 1), (1, 4), (-1, 12), (-1, 24), (0, 1), (0, 1), (0, 1)),
    ((0, 1), (1, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1),
     (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((1, 8), (0, 1), (-1, 2), (0, 1), (0, 1), (0, 1), (-1, 8),
     (-1, 24), (1, 24), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((1, 12), (1, 12), (1, 12), (-1, 12), (0, 1), (0, 1), (-1, 24),
     (-1, 24), (0, 1), (-1, 24), (-1, 24), (0, 1), (1, 24), (1, 24), (0, 1)),
    ((1, 12), (1, 12), (1, 12), (-1, 24), (-1, 24), (0, 1), (-1, 12),
     (0, 1), (0, 1), (-1, 24), (-1, 24), (0, 1), (1, 24), (0, 1), (1, 24)),
    ((1, 8), (-1, 2), (0, 1), (-1, 8), (-1, 24), (1, 24), (0, 1),
     (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((-1, 6), (0, 1), (-1, 6), (0, 1), (0, 1), (0, 1), (1, 12),
     (1, 12), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((-1, 12), (-1, 12), (-1, 12), (1, 24), (1, 24), (0, 1), (1, 24),
     (1, 24), (0, 1), (0, 1), (1, 12), (0, 1), (0, 1), (-1, 24), (-1, 24)),
    ((-1, 6), (-1, 6), (0, 1), (1, 12), (1, 12), (0, 1), (0, 1),
     (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((-1, 8), (0, 1), (1, 2), (0, 1), (0, 1), (0, 1), (1, 4),
     (-1, 12), (-1, 24), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((-1, 8), (1, 2), (0, 1), (1, 4), (-1, 12), (-1, 24), (0, 1),
     (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
    ((1, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1),
     (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
)


@dataclass(frozen=True)
class Chapter6ArbSymmetricFourthTensor:
    """Arb enclosure of all independent entries of a symmetric fourth tensor."""

    directions: tuple[tuple[int, int, int], ...]
    normalized_directional_balls: tuple[Any, ...]
    homogeneous_directional_balls: tuple[Any, ...]
    component_balls: Mapping[tuple[int, int, int], Any]
    frobenius_norm_upper_bound: float
    exact_frame_certified: bool
    symmetric_fourth_tensor_enclosed: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_frame_certified
            and self.symmetric_fourth_tensor_enclosed
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_symmetric_fourth_tensor_enclosed"
        )


def _outward_float_upper(value: Any) -> float:
    upper = float(value.upper())
    if not math.isfinite(upper) or upper < 0.0:
        raise ValueError("Arb upper bound must be finite and nonnegative")
    return math.nextafter(upper, math.inf)


def _arb_rational(numerator: int, denominator: int, arb: Any) -> Any:
    if denominator <= 0:
        raise RuntimeError("stored reconstruction denominator must be positive")
    return arb(numerator) / arb(denominator)


def evaluate_chapter6_arb_symmetric_fourth_tensor(
    directional_balls: Sequence[Any],
) -> Chapter6ArbSymmetricFourthTensor:
    """Reconstruct a fourth tensor from normalized directional evaluations."""

    values = tuple(directional_balls)
    if len(values) != 15:
        raise ValueError("directional_balls must contain exactly 15 values")
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in values
    ):
        raise ValueError("every directional value must be a finite Arb ball")

    arb, _, _ = _load_flint()
    homogeneous = tuple(
        value * sum(entry * entry for entry in direction) ** 2
        for value, direction in zip(values, CHAPTER6_P246_TENSOR_DIRECTIONS)
    )

    components: dict[tuple[int, int, int], Any] = {}
    for alpha, inverse_row in zip(
        CHAPTER6_P246_FOURTH_MULTI_INDICES,
        CHAPTER6_P246_FOURTH_RECONSTRUCTION_INVERSE,
    ):
        component = arb(0)
        for coefficient, value in zip(inverse_row, homogeneous):
            numerator, denominator = coefficient
            if numerator:
                component += _arb_rational(numerator, denominator, arb) * value
        if not component.is_finite():
            raise RuntimeError("tensor reconstruction produced a nonfinite ball")
        components[alpha] = component

    frobenius_squared = arb(0)
    for alpha, component in components.items():
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        component_upper = arb(abs(component).upper())
        frobenius_squared += multiplicity * component_upper**2
    frobenius_upper = _outward_float_upper(frobenius_squared.sqrt())

    return Chapter6ArbSymmetricFourthTensor(
        directions=CHAPTER6_P246_TENSOR_DIRECTIONS,
        normalized_directional_balls=values,
        homogeneous_directional_balls=homogeneous,
        component_balls=MappingProxyType(components),
        frobenius_norm_upper_bound=frobenius_upper,
        exact_frame_certified=True,
        symmetric_fourth_tensor_enclosed=True,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_arb_symmetric_fourth_tensor_enclosed",
    )
