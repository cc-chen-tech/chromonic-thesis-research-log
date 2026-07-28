"""Arb all-length majorant for a full-sphere high-direction block envelope."""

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
from chromonic.chapter6_wlc_arb_sparse_ordered_exp import (
    evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)


@dataclass(frozen=True)
class Chapter6ArbBlockGrandResponseMajorant:
    """Uniform normalized grand-response bound for one endpoint block."""

    block_count: int
    endpoint_block_index: int
    precision_bits: int
    base_comparison_spectral_upper: float
    comparison_gap_lower: float
    normalized_grand_response_upper: float
    base_comparison_spectrum_enclosed: bool
    ordered_two_insertion_paths_enclosed: bool
    infinite_length_sum_certified: bool
    fixed_mass_dominated_by_grand_response: bool
    full_sphere_insertion_envelope_consumed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.block_count > 0
            and 0 <= self.endpoint_block_index < self.block_count
            and self.precision_bits >= 64
            and self.base_comparison_spectral_upper < 0.0
            and self.comparison_gap_lower > 0.0
            and math.isfinite(self.normalized_grand_response_upper)
            and self.normalized_grand_response_upper >= 0.0
            and self.base_comparison_spectrum_enclosed
            and self.ordered_two_insertion_paths_enclosed
            and self.infinite_length_sum_certified
            and self.fixed_mass_dominated_by_grand_response
            and self.full_sphere_insertion_envelope_consumed
            and self.status
            == "chapter6_arb_block_grand_response_majorant_closed"
        )


def _finite_symmetric_matrix(
    values: object,
    name: str,
    *,
    offdiagonal_nonnegative: bool,
    all_nonnegative: bool,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError(f"{name} must be a finite nonempty square matrix")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError(f"{name} must be symmetric")
    if all_nonnegative and np.any(matrix < 0.0):
        raise ValueError(f"{name} must be entrywise nonnegative")
    if offdiagonal_nonnegative:
        offdiagonal = matrix.copy()
        np.fill_diagonal(offdiagonal, 0.0)
        if np.any(offdiagonal < 0.0):
            raise ValueError(f"{name} must be Metzler")
    return matrix


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real number")
    return result


def _arb_matrix(values: np.ndarray, arb_mat: Any) -> Any:
    result = arb_mat(values.shape[0], values.shape[1])
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            result[row, column] = chapter6_enclose_binary64(
                float(values[row, column])
            )
    return result


def evaluate_chapter6_arb_block_grand_response_majorant(
    *,
    base_comparison_matrix: object,
    insertion_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    full_sphere_insertion_envelope_consumed: bool,
    precision_bits: int = 128,
) -> Chapter6ArbBlockGrandResponseMajorant:
    """Enclose the all-length response of a nonnegative block comparison.

    The sparse lifted resolvent encloses one ordered insertion path.  Twice
    that path is the complete second derivative for identical insertions.
    The fixed-mass response subtracts a positive scalar Schur complement from
    the grand response, so the latter is also a valid positive-semidefinite
    upper majorant.
    """

    base = _finite_symmetric_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        offdiagonal_nonnegative=True,
        all_nonnegative=False,
    )
    insertion = _finite_symmetric_matrix(
        insertion_block_norm_matrix,
        "insertion_block_norm_matrix",
        offdiagonal_nonnegative=False,
        all_nonnegative=True,
    )
    if insertion.shape != base.shape:
        raise ValueError("base and insertion matrices must have one shape")
    count = base.shape[0]
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, Integral)
        or not 0 <= int(endpoint_block_index) < count
    ):
        raise ValueError("endpoint_block_index must select one block")
    endpoint = int(endpoint_block_index)
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    if not isinstance(full_sphere_insertion_envelope_consumed, bool):
        raise TypeError(
            "full_sphere_insertion_envelope_consumed must be boolean"
        )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or int(precision_bits) < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)

    spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        base,
        precision_bits=precision,
    )
    spectral_upper = spectral.maximum_eigenvalue_upper_bound
    if spectral_upper >= 0.0:
        raise ValueError("base_comparison_matrix must generate decay")
    gap = math.nextafter(-spectral_upper, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        base_ball = _arb_matrix(base, arb_mat)
        insertion_ball = _arb_matrix(insertion, arb_mat)
        zero = arb_mat(count, count)
        ordered = (
            evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
                common_generator_coefficient_blocks=(
                    base_ball,
                    zero,
                    zero,
                ),
                first_direction_ball=insertion_ball,
                second_direction_ball=insertion_ball,
                precision_bits=precision,
                output_row=endpoint,
                output_column=endpoint,
            )
        )
        response_ball = (
            arb(2)
            * chapter6_enclose_binary64(activity)
            / chapter6_enclose_binary64(density)
            * ordered.aggregate_series[0]
        )
        response_upper = math.nextafter(
            float(abs(response_ball).upper()),
            math.inf,
        )
    finally:
        ctx.prec = previous

    radius_upper = math.nextafter(math.exp(-gap), math.inf)
    infinite = bool(
        ordered.closed
        and response_ball.is_finite()
        and 0.0 < radius_upper < 1.0
    )
    prerequisites = bool(
        spectral.closed
        and ordered.closed
        and infinite
        and math.isfinite(response_upper)
    )
    fixed_mass_dominated = prerequisites
    closed = bool(
        prerequisites
        and fixed_mass_dominated
        and full_sphere_insertion_envelope_consumed
    )
    return Chapter6ArbBlockGrandResponseMajorant(
        block_count=count,
        endpoint_block_index=endpoint,
        precision_bits=precision,
        base_comparison_spectral_upper=spectral_upper,
        comparison_gap_lower=gap,
        normalized_grand_response_upper=response_upper,
        base_comparison_spectrum_enclosed=spectral.closed,
        ordered_two_insertion_paths_enclosed=ordered.closed,
        infinite_length_sum_certified=infinite,
        fixed_mass_dominated_by_grand_response=fixed_mass_dominated,
        full_sphere_insertion_envelope_consumed=(
            full_sphere_insertion_envelope_consumed
        ),
        status=(
            "chapter6_arb_block_grand_response_majorant_closed"
            if closed
            else "chapter6_arb_block_grand_response_majorant_not_closed"
        ),
    )
