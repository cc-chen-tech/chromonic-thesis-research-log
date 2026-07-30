"""Exact directional reconstruction of a symmetric fourth tensor in 3D."""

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


@dataclass(frozen=True)
class Chapter6SymmetricFourthFrame:
    """Minimal exact directional frame for a symmetric fourth tensor."""

    dimension: int
    component_count: int
    multi_indices: tuple[tuple[int, ...], ...]
    directions: tuple[tuple[int, ...], ...]
    evaluation_matrix: tuple[tuple[Fraction, ...], ...]
    reconstruction_inverse: tuple[tuple[Fraction, ...], ...]
    exact_frame_certified: bool


@dataclass(frozen=True)
class Chapter6ArbSymmetricFourthTensorND:
    """Arb enclosure of a symmetric fourth tensor in one finite dimension."""

    dimension: int
    component_count: int
    frame: Chapter6SymmetricFourthFrame
    normalized_directional_balls: tuple[Any, ...]
    homogeneous_directional_balls: tuple[Any, ...]
    component_balls: Mapping[tuple[int, ...], Any]
    frobenius_norm_upper_bound: float
    exact_frame_certified: bool
    symmetric_fourth_tensor_enclosed: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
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
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_symmetric_fourth_tensor_nd_enclosed"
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


def _fourth_multi_indices(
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

    return compositions(4, dimension)


def _fourth_evaluation_row(
    direction: tuple[int, ...],
    multi_indices: tuple[tuple[int, ...], ...],
) -> tuple[Fraction, ...]:
    return tuple(
        Fraction(
            math.factorial(4),
            math.prod(math.factorial(value) for value in alpha),
        )
        * math.prod(
            coordinate**power
            for coordinate, power in zip(direction, alpha)
        )
        for alpha in multi_indices
    )


def _fraction_rank(rows: Sequence[Sequence[Fraction]]) -> int:
    matrix = [list(row) for row in rows]
    if not matrix:
        return 0
    row_count = len(matrix)
    column_count = len(matrix[0])
    pivot_row = 0
    for column in range(column_count):
        pivot = next(
            (
                row
                for row in range(pivot_row, row_count)
                if matrix[row][column]
            ),
            None,
        )
        if pivot is None:
            continue
        matrix[pivot_row], matrix[pivot] = matrix[pivot], matrix[pivot_row]
        pivot_value = matrix[pivot_row][column]
        matrix[pivot_row] = [
            value / pivot_value for value in matrix[pivot_row]
        ]
        for row in range(pivot_row + 1, row_count):
            factor = matrix[row][column]
            if factor:
                matrix[row] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(
                        matrix[row],
                        matrix[pivot_row],
                    )
                ]
        pivot_row += 1
        if pivot_row == row_count:
            break
    return pivot_row


def _fraction_inverse(
    matrix: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    size = len(matrix)
    augmented = [
        [
            *row,
            *(
                Fraction(int(index == column))
                for column in range(size)
            ),
        ]
        for index, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = next(
            (
                row
                for row in range(column, size)
                if augmented[row][column]
            ),
            None,
        )
        if pivot is None:
            raise RuntimeError("directional evaluation matrix is singular")
        augmented[column], augmented[pivot] = (
            augmented[pivot],
            augmented[column],
        )
        pivot_value = augmented[column][column]
        augmented[column] = [
            value / pivot_value for value in augmented[column]
        ]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(
                        augmented[row],
                        augmented[column],
                    )
                ]
    return tuple(
        tuple(row[size:]) for row in augmented
    )


@lru_cache(maxsize=6)
def chapter6_symmetric_fourth_frame(
    dimension: int,
) -> Chapter6SymmetricFourthFrame:
    """Construct a minimal exact integer-direction frame up to dimension six."""

    if isinstance(dimension, bool) or not isinstance(dimension, Integral):
        raise TypeError("dimension must be an integer between one and six")
    value = int(dimension)
    if value < 1 or value > 6:
        raise ValueError("dimension must be between one and six")
    multi_indices = _fourth_multi_indices(value)
    component_count = math.comb(value + 3, 4)
    if len(multi_indices) != component_count:
        raise RuntimeError("fourth multi-index count is inconsistent")

    if value > 4:
        # The degree-four simplex lattice is unisolvent for homogeneous
        # degree-four polynomials.  It avoids a combinatorial candidate search
        # while retaining an exact square rational evaluation matrix.
        directions = multi_indices
        evaluation = tuple(
            _fourth_evaluation_row(direction, multi_indices)
            for direction in directions
        )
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
        return Chapter6SymmetricFourthFrame(
            dimension=value,
            component_count=component_count,
            multi_indices=multi_indices,
            directions=directions,
            evaluation_matrix=evaluation,
            reconstruction_inverse=inverse,
            exact_frame_certified=exact,
        )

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
        row = _fourth_evaluation_row(direction, multi_indices)
        candidate_rank = _fraction_rank((*selected_rows, row))
        if candidate_rank > rank:
            selected_directions.append(direction)
            selected_rows.append(row)
            rank = candidate_rank
            if rank == component_count:
                break
    if rank != component_count:
        raise RuntimeError("could not construct a full fourth-tensor frame")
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
    return Chapter6SymmetricFourthFrame(
        dimension=value,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=tuple(selected_directions),
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=exact,
    )


def chapter6_symmetric_fourth_frame_from_directions(
    directions: Sequence[Sequence[int]],
) -> Chapter6SymmetricFourthFrame:
    """Validate one caller-supplied minimal exact fourth-order frame."""

    if isinstance(directions, (str, bytes)):
        raise TypeError("directions must be a sequence")
    try:
        normalized = tuple(tuple(direction) for direction in directions)
    except TypeError as error:
        raise TypeError("directions must be a rectangular integer sequence") from error
    if not normalized:
        raise ValueError("directions must be nonempty")
    dimension = len(normalized[0])
    if not 1 <= dimension <= 6:
        raise ValueError("direction dimension must lie between one and six")
    component_count = math.comb(dimension + 3, 4)
    if len(normalized) != component_count:
        raise ValueError(
            "directions must contain exactly one minimal fourth-order frame"
        )
    if any(
        len(direction) != dimension
        or any(
            isinstance(entry, bool) or not isinstance(entry, Integral)
            for entry in direction
        )
        or not any(direction)
        for direction in normalized
    ):
        raise ValueError("every direction must be one nonzero integer vector")
    integer_directions = tuple(
        tuple(int(entry) for entry in direction)
        for direction in normalized
    )
    if len(set(integer_directions)) != component_count:
        raise ValueError("directions must be unique")
    multi_indices = _fourth_multi_indices(dimension)
    evaluation = tuple(
        _fourth_evaluation_row(direction, multi_indices)
        for direction in integer_directions
    )
    if _fraction_rank(evaluation) != component_count:
        raise ValueError("directions do not span the fourth-order polynomials")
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
    if not exact:  # pragma: no cover - exact rational arithmetic
        raise RuntimeError("explicit fourth-order frame inverse did not close")
    return Chapter6SymmetricFourthFrame(
        dimension=dimension,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=integer_directions,
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=True,
    )


@lru_cache(maxsize=1)
def chapter6_p2468_anchored_fourth_frame() -> Chapter6SymmetricFourthFrame:
    """Extend the established P246 frame by exactly twenty P8 directions."""

    dimension = 4
    multi_indices = _fourth_multi_indices(dimension)
    component_count = math.comb(dimension + 3, 4)
    selected_directions = [
        (*direction, 0) for direction in CHAPTER6_P246_TENSOR_DIRECTIONS
    ]
    selected_rows = [
        _fourth_evaluation_row(direction, multi_indices)
        for direction in selected_directions
    ]
    rank = _fraction_rank(selected_rows)
    if rank != 15:
        raise RuntimeError("embedded P246 directions lost exact rank")

    candidates = []
    for direction in itertools.product(range(-2, 3), repeat=dimension):
        if not any(direction) or direction[-1] == 0:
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
    for direction in candidates:
        row = _fourth_evaluation_row(direction, multi_indices)
        candidate_rank = _fraction_rank((*selected_rows, row))
        if candidate_rank > rank:
            selected_directions.append(direction)
            selected_rows.append(row)
            rank = candidate_rank
            if rank == component_count:
                break
    if rank != component_count:
        raise RuntimeError("could not extend P246 to an exact P2468 frame")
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
    return Chapter6SymmetricFourthFrame(
        dimension=dimension,
        component_count=component_count,
        multi_indices=multi_indices,
        directions=tuple(selected_directions),
        evaluation_matrix=evaluation,
        reconstruction_inverse=inverse,
        exact_frame_certified=exact,
    )


def evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
    directional_balls: Sequence[Any],
    dimension: int | None = None,
    frame: Chapter6SymmetricFourthFrame | None = None,
) -> Chapter6ArbSymmetricFourthTensorND:
    """Reconstruct an N-dimensional fourth tensor from normalized directions."""

    if frame is None:
        if dimension is None:
            raise ValueError("dimension or frame must be supplied")
        frame = chapter6_symmetric_fourth_frame(dimension)
    elif not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame must be a Chapter6SymmetricFourthFrame")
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
        value * sum(entry * entry for entry in direction) ** 2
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
    enclosed = bool(frame.exact_frame_certified and all(
        component.is_finite() for component in components.values()
    ))
    return Chapter6ArbSymmetricFourthTensorND(
        dimension=frame.dimension,
        component_count=frame.component_count,
        frame=frame,
        normalized_directional_balls=values,
        homogeneous_directional_balls=homogeneous,
        component_balls=MappingProxyType(components),
        frobenius_norm_upper_bound=frobenius_upper,
        exact_frame_certified=frame.exact_frame_certified,
        symmetric_fourth_tensor_enclosed=enclosed,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_symmetric_fourth_tensor_nd_enclosed"
            if enclosed
            else "chapter6_arb_symmetric_fourth_tensor_nd_not_enclosed"
        ),
    )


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
