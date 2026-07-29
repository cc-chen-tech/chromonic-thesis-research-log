"""Finite-support Arb hull for normalized Chapter 6 high directions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _lower_triangle_symmetric_projection,
)


@dataclass(frozen=True)
class Chapter6ArbNormalizedHighDirectionHull:
    """Entrywise hull of every finite normalized high Gaunt insertion."""

    high_degrees: tuple[int, ...]
    minimum_high_degree: int
    maximum_explicit_degree: int
    basis_maximum_degree: int
    gaunt_selection_limit: int
    angular_dimension: int
    precision_bits: int
    normalized_direction_balls: tuple[Any, ...]
    normalized_direction_ball: Any
    maximum_entry_radius: float
    binary64_gaunt_inputs_enclosed: bool
    every_normalized_direction_enclosed: bool
    normalized_direction_hull_enclosed: bool
    gaunt_selection_tail_zero: bool
    finite_all_degree_hull_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_degrees
            == tuple(
                range(
                    self.minimum_high_degree,
                    self.gaunt_selection_limit + 1,
                    2,
                )
            )
            and self.maximum_explicit_degree == self.gaunt_selection_limit
            and self.gaunt_selection_limit == 2 * self.basis_maximum_degree
            and self.angular_dimension > 0
            and self.precision_bits >= 64
            and len(self.normalized_direction_balls)
            == len(self.high_degrees)
            and self.maximum_entry_radius >= 0.0
            and self.binary64_gaunt_inputs_enclosed
            and self.every_normalized_direction_enclosed
            and self.normalized_direction_hull_enclosed
            and self.gaunt_selection_tail_zero
            and self.finite_all_degree_hull_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_normalized_high_direction_hull_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbSignedHighDirectionSumHull:
    """Entrywise hull of every signed sum of normalized high directions."""

    source_high_degrees: tuple[int, ...]
    multiplicity: int
    angular_dimension: int
    precision_bits: int
    signed_sum_direction_ball: Any
    maximum_entry_radius: float
    source_hull_enclosed: bool
    every_signed_sum_enclosed: bool
    polarization_sum_hull_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.source_high_degrees
            and self.multiplicity > 0
            and self.angular_dimension > 0
            and self.precision_bits >= 64
            and self.maximum_entry_radius >= 0.0
            and self.source_hull_enclosed
            and self.every_signed_sum_enclosed
            and self.polarization_sum_hull_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_signed_high_direction_sum_hull_closed"
        )


@dataclass(frozen=True)
class Chapter6NormalizedHighBlockOperatorEnvelope:
    """Dimension-free block bounds for signed normalized Legendre insertions."""

    high_multiplicity: int
    block_count: int
    single_direction_operator_norm_upper: float
    signed_sum_operator_norm_upper: float
    block_operator_norm_upper: np.ndarray
    real_spherical_harmonic_addition_bound: bool
    normalized_legendre_multiplication_contractive: bool
    orthogonal_projection_blocks_contractive: bool
    signed_sum_triangle_bound_enclosed: bool
    continuum_high_direction_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        matrix = np.asarray(self.block_operator_norm_upper, dtype=float)
        return bool(
            self.high_multiplicity > 0
            and self.block_count >= 2
            and self.single_direction_operator_norm_upper == 1.0
            and self.signed_sum_operator_norm_upper
            == float(self.high_multiplicity)
            and matrix.shape == (self.block_count, self.block_count)
            and np.array_equal(
                matrix,
                np.full(matrix.shape, self.signed_sum_operator_norm_upper),
            )
            and self.real_spherical_harmonic_addition_bound
            and self.normalized_legendre_multiplication_contractive
            and self.orthogonal_projection_blocks_contractive
            and self.signed_sum_triangle_bound_enclosed
            and self.continuum_high_direction_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_normalized_high_block_operator_envelope_closed"
        )


def _validated_even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree <= 0 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def _validated_positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def evaluate_chapter6_normalized_high_block_operator_envelope(
    *,
    high_multiplicity: int,
    block_count: int,
) -> Chapter6NormalizedHighBlockOperatorEnvelope:
    """Enclose every full-sphere block of a signed sum without a dimension factor.

    For the real basis normalized in ``dOmega/(4 pi)``, the addition theorem
    gives ``sum_m Y_lm(u)^2=2l+1``.  Hence multiplication by
    ``Y_lm/sqrt(2l+1)`` has full ``L2`` operator norm at most one for every
    signed order.  The axisymmetric case is multiplication by ``P_l``.
    Orthogonal projections cannot increase that norm, and a signed sum of
    ``k`` such insertions is bounded by ``k`` in every block.
    """

    multiplicity = _validated_positive_integer(
        high_multiplicity,
        "high_multiplicity",
    )
    count = _validated_positive_integer(block_count, "block_count")
    if count < 2:
        raise ValueError("block_count must be at least two")
    upper = float(multiplicity)
    matrix = np.full((count, count), upper, dtype=float)
    matrix.setflags(write=False)
    return Chapter6NormalizedHighBlockOperatorEnvelope(
        high_multiplicity=multiplicity,
        block_count=count,
        single_direction_operator_norm_upper=1.0,
        signed_sum_operator_norm_upper=upper,
        block_operator_norm_upper=matrix,
        real_spherical_harmonic_addition_bound=True,
        normalized_legendre_multiplication_contractive=True,
        orthogonal_projection_blocks_contractive=True,
        signed_sum_triangle_bound_enclosed=True,
        continuum_high_direction_enclosed=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_normalized_high_block_operator_envelope_closed",
    )


def evaluate_chapter6_arb_normalized_high_direction_hull(
    *,
    high_gaunt_matrices: object,
    high_degrees: object,
    basis_maximum_degree: int,
    precision_bits: int = 128,
) -> Chapter6ArbNormalizedHighDirectionHull:
    """Enclose ``-G_l/sqrt(2l+1)`` through the finite Gaunt limit."""

    if isinstance(high_gaunt_matrices, (str, bytes)):
        raise TypeError("high_gaunt_matrices must be a sequence")
    if isinstance(high_degrees, (str, bytes)):
        raise TypeError("high_degrees must be a sequence")
    try:
        raw_matrices = tuple(high_gaunt_matrices)  # type: ignore[arg-type]
        raw_degrees = tuple(high_degrees)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "high Gaunt matrices and degrees must be sequences"
        ) from error
    if not raw_matrices or len(raw_matrices) != len(raw_degrees):
        raise ValueError(
            "high Gaunt matrices and degrees must have the same nonzero length"
        )
    degrees = tuple(
        _validated_even_degree(value, f"high_degrees[{index}]")
        for index, value in enumerate(raw_degrees)
    )
    basis_maximum = _validated_positive_integer(
        basis_maximum_degree,
        "basis_maximum_degree",
    )
    selection_limit = 2 * basis_maximum
    expected = tuple(range(degrees[0], selection_limit + 1, 2))
    if degrees != expected:
        raise ValueError(
            "high_degrees must exhaust the finite Gaunt support"
        )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")

    projected = []
    dimension = None
    for index, raw_matrix in enumerate(raw_matrices):
        values = np.asarray(raw_matrix, dtype=float)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[0] != values.shape[1]
            or np.any(~np.isfinite(values))
        ):
            raise ValueError("every high Gaunt matrix must be finite square")
        if dimension is None:
            dimension = int(values.shape[0])
        elif values.shape != (dimension, dimension):
            raise ValueError("every high Gaunt matrix must have one shape")
        projected.append(
            _lower_triangle_symmetric_projection(
                values,
                f"high_gaunt_matrices[{index}]",
            )
        )
    if dimension is None:
        raise RuntimeError("high Gaunt dimension was not initialized")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        normalized = []
        inputs_enclosed = True
        for degree, values in zip(degrees, projected):
            gaunt_ball = _arb_matrix_from_binary64(values, arb_mat)
            denominator = chapter6_enclose_binary64(
                float(2 * degree + 1)
            ).sqrt()
            direction = gaunt_ball * (-arb(1) / denominator)
            normalized.append(direction)
            inputs_enclosed = bool(
                inputs_enclosed
                and all(
                    gaunt_ball[row, column].contains(
                        float(values[row, column])
                    )
                    for row in range(dimension)
                    for column in range(dimension)
                )
            )

        hull = arb_mat(dimension, dimension)
        for row in range(dimension):
            for column in range(row, dimension):
                value = normalized[0][row, column]
                for direction in normalized[1:]:
                    value = value.union(direction[row, column])
                hull[row, column] = value
                hull[column, row] = value

        directions_enclosed = bool(
            all(
                hull[row, column].contains(direction[row, column])
                for direction in normalized
                for row in range(dimension)
                for column in range(dimension)
            )
        )
        hull_enclosed = bool(
            all(
                hull[row, column].is_finite()
                and hull[row, column].overlaps(hull[column, row])
                for row in range(dimension)
                for column in range(dimension)
            )
        )
        maximum_radius = max(
            float(hull[row, column].rad())
            for row in range(dimension)
            for column in range(dimension)
        )
    finally:
        ctx.prec = previous

    selection_tail = bool(degrees[-1] == selection_limit)
    enclosed = bool(
        inputs_enclosed
        and directions_enclosed
        and hull_enclosed
        and selection_tail
        and math.isfinite(maximum_radius)
    )
    return Chapter6ArbNormalizedHighDirectionHull(
        high_degrees=degrees,
        minimum_high_degree=degrees[0],
        maximum_explicit_degree=degrees[-1],
        basis_maximum_degree=basis_maximum,
        gaunt_selection_limit=selection_limit,
        angular_dimension=dimension,
        precision_bits=precision_bits,
        normalized_direction_balls=tuple(normalized),
        normalized_direction_ball=hull,
        maximum_entry_radius=maximum_radius,
        binary64_gaunt_inputs_enclosed=inputs_enclosed,
        every_normalized_direction_enclosed=directions_enclosed,
        normalized_direction_hull_enclosed=hull_enclosed,
        gaunt_selection_tail_zero=selection_tail,
        finite_all_degree_hull_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_normalized_high_direction_hull_closed"
            if enclosed
            else "chapter6_arb_normalized_high_direction_hull_open"
        ),
    )


def evaluate_chapter6_arb_signed_high_direction_sum_hull(
    source_hull: Chapter6ArbNormalizedHighDirectionHull,
    *,
    multiplicity: int,
) -> Chapter6ArbSignedHighDirectionSumHull:
    """Enclose every polarization sum ``sum_j eps_j D_lj``.

    Each entry of a signed source direction belongs to the symmetric interval
    hull of the corresponding source entry.  The Minkowski sum of
    ``multiplicity`` such intervals is exactly their integer dilation.
    """

    if not isinstance(source_hull, Chapter6ArbNormalizedHighDirectionHull):
        raise TypeError("source_hull has the wrong type")
    if not source_hull.closed:
        raise ValueError("source_hull must be closed")
    count = _validated_positive_integer(multiplicity, "multiplicity")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = source_hull.precision_bits
        dimension = source_hull.angular_dimension
        signed_sum = arb_mat(dimension, dimension)
        for row in range(dimension):
            for column in range(row, dimension):
                source = source_hull.normalized_direction_ball[row, column]
                symmetric = source.union(-source)
                value = symmetric * arb(count)
                signed_sum[row, column] = value
                signed_sum[column, row] = value
        hull_enclosed = bool(
            all(
                signed_sum[row, column].is_finite()
                and signed_sum[row, column].overlaps(
                    signed_sum[column, row]
                )
                for row in range(dimension)
                for column in range(dimension)
            )
        )
        maximum_radius = max(
            float(signed_sum[row, column].rad())
            for row in range(dimension)
            for column in range(dimension)
        )
    finally:
        ctx.prec = previous

    enclosed = bool(
        source_hull.closed
        and hull_enclosed
        and math.isfinite(maximum_radius)
    )
    return Chapter6ArbSignedHighDirectionSumHull(
        source_high_degrees=source_hull.high_degrees,
        multiplicity=count,
        angular_dimension=source_hull.angular_dimension,
        precision_bits=source_hull.precision_bits,
        signed_sum_direction_ball=signed_sum,
        maximum_entry_radius=maximum_radius,
        source_hull_enclosed=source_hull.closed,
        every_signed_sum_enclosed=enclosed,
        polarization_sum_hull_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_signed_high_direction_sum_hull_closed"
            if enclosed
            else "chapter6_arb_signed_high_direction_sum_hull_open"
        ),
    )
