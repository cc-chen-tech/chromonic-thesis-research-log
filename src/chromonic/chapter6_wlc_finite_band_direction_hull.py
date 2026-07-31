"""Arb Cauchy hulls for whitened finite-band interaction directions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _lower_triangle_symmetric_projection,
    _outward_float_upper,
)


@dataclass(frozen=True)
class Chapter6ArbFiniteBandEnergyDirectionHull:
    """Entrywise Cauchy hull of one finite energy-normalized modal group."""

    degrees: tuple[int, ...]
    interaction_weights: tuple[float, ...]
    angular_dimension: int
    precision_bits: int
    energy_direction_ball: Any
    maximum_entry_radius: float
    binary64_inputs_enclosed: bool
    every_unit_energy_direction_enclosed: bool
    energy_direction_hull_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.degrees
            and len(self.degrees) == len(self.interaction_weights)
            and self.angular_dimension > 0
            and self.precision_bits >= 64
            and self.maximum_entry_radius >= 0.0
            and self.binary64_inputs_enclosed
            and self.every_unit_energy_direction_enclosed
            and self.energy_direction_hull_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_finite_band_energy_direction_hull_closed"
        )


def _validated_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree <= 0 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a positive real scalar")
    return scalar


def evaluate_chapter6_arb_finite_band_energy_direction_hull(
    *,
    gaunt_matrices: object,
    interaction_weights: object,
    degrees: object,
    precision_bits: int = 128,
) -> Chapter6ArbFiniteBandEnergyDirectionHull:
    """Enclose every unit combination of ``-sqrt(w_l) G_l``."""

    if any(
        isinstance(value, (str, bytes))
        for value in (gaunt_matrices, interaction_weights, degrees)
    ):
        raise TypeError("finite-band inputs must be sequences")
    try:
        raw_gaunts = tuple(gaunt_matrices)  # type: ignore[arg-type]
        raw_weights = tuple(interaction_weights)  # type: ignore[arg-type]
        raw_degrees = tuple(degrees)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("finite-band inputs must be sequences") from error
    if not (
        len(raw_gaunts) == len(raw_weights) == len(raw_degrees) > 0
    ):
        raise ValueError("finite-band inputs must have one nonzero length")
    validated_degrees = tuple(
        _validated_degree(value, f"degrees[{index}]")
        for index, value in enumerate(raw_degrees)
    )
    if any(
        right <= left
        for left, right in zip(
            validated_degrees,
            validated_degrees[1:],
        )
    ):
        raise ValueError("degrees must be strictly increasing")
    weights = tuple(
        _positive_real(value, f"interaction_weights[{index}]")
        for index, value in enumerate(raw_weights)
    )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")

    matrices = []
    dimension = None
    for index, raw in enumerate(raw_gaunts):
        values = np.asarray(raw, dtype=float)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[0] != values.shape[1]
            or np.any(~np.isfinite(values))
        ):
            raise ValueError("every Gaunt matrix must be finite and square")
        if dimension is None:
            dimension = int(values.shape[0])
        elif values.shape != (dimension, dimension):
            raise ValueError("every Gaunt matrix must have one shape")
        matrices.append(
            _lower_triangle_symmetric_projection(
                values,
                f"gaunt_matrices[{index}]",
            )
        )
    if dimension is None:
        raise RuntimeError("finite-band direction dimension was not set")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        directions = []
        inputs_enclosed = True
        for matrix, weight in zip(matrices, weights):
            matrix_ball = _arb_matrix_from_binary64(matrix, arb_mat)
            direction = matrix_ball * (
                -chapter6_enclose_binary64(weight).sqrt()
            )
            directions.append(direction)
            inputs_enclosed = bool(
                inputs_enclosed
                and all(
                    matrix_ball[row, column].contains(
                        float(matrix[row, column])
                    )
                    for row in range(dimension)
                    for column in range(dimension)
                )
            )

        hull = arb_mat(dimension, dimension)
        maximum_radius = 0.0
        for row in range(dimension):
            for column in range(row, dimension):
                radius_ball = sum(
                    (
                        direction[row, column] ** 2
                        for direction in directions
                    ),
                    arb(0),
                ).sqrt()
                radius = _outward_float_upper(abs(radius_ball))
                maximum_radius = max(maximum_radius, radius)
                value = arb(0, repr(radius))
                hull[row, column] = value
                hull[column, row] = value
        hull_enclosed = bool(
            all(
                hull[row, column].is_finite()
                and hull[row, column].overlaps(hull[column, row])
                for row in range(dimension)
                for column in range(dimension)
            )
        )
        pure_directions_enclosed = bool(
            all(
                hull[row, column].contains(direction[row, column])
                for direction in directions
                for row in range(dimension)
                for column in range(dimension)
            )
        )
    finally:
        ctx.prec = previous

    enclosed = bool(
        inputs_enclosed
        and pure_directions_enclosed
        and hull_enclosed
        and math.isfinite(maximum_radius)
    )
    return Chapter6ArbFiniteBandEnergyDirectionHull(
        degrees=validated_degrees,
        interaction_weights=weights,
        angular_dimension=dimension,
        precision_bits=precision_bits,
        energy_direction_ball=hull,
        maximum_entry_radius=maximum_radius,
        binary64_inputs_enclosed=inputs_enclosed,
        every_unit_energy_direction_enclosed=enclosed,
        energy_direction_hull_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_finite_band_energy_direction_hull_closed"
            if enclosed
            else "chapter6_arb_finite_band_energy_direction_hull_open"
        ),
    )
