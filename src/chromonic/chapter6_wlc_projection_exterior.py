"""Marked block-norm majorants for Chapter 6 angular projection errors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    Chapter6SymmetricCubicFrame,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)


@dataclass(frozen=True)
class Chapter6ArbProjectionExteriorOneHighJet:
    """One-high correlated response from paths that visit the omitted block."""

    precision_bits: int
    projected_spectral_upper: float
    exterior_spectral_upper: float
    base_cross_norm_upper: float
    marked_majorant_spectral_upper: float
    marked_majorant_gap_lower: float
    exterior_response_ball: Any
    exterior_response_upper: float
    marked_path_majorant_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.marked_majorant_gap_lower > 0.0
            and self.exterior_response_upper >= 0.0
            and self.marked_path_majorant_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_projection_exterior_one_high_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbProjectionExteriorOneHighTensor:
    """Cubic reconstruction bound for one omitted angular block."""

    direction_count: int
    precision_bits: int
    directional_jets: tuple[Chapter6ArbProjectionExteriorOneHighJet, ...]
    fixed_slot_cubic_frobenius_upper: float
    embedded_fourth_frobenius_upper: float
    maximum_directional_exterior_upper: float
    every_directional_majorant_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_count == len(self.directional_jets)
            and self.fixed_slot_cubic_frobenius_upper >= 0.0
            and self.embedded_fourth_frobenius_upper
            >= 2.0 * self.fixed_slot_cubic_frobenius_upper
            and self.every_directional_majorant_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_projection_exterior_one_high_tensor_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbMarkedBlockProjectionExteriorJet:
    """Projection-exterior response retaining multiple finite angular shells."""

    block_count: int
    finite_block_count: int
    tail_block_index: int
    endpoint_block_index: int
    marked_dimension: int
    precision_bits: int
    base_comparison_spectral_upper: float
    marked_majorant_gap_lower: float
    exterior_response_ball: Any
    exterior_response_upper: float
    base_comparison_spectrum_enclosed: bool
    marked_path_majorant_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.block_count == self.finite_block_count + 1
            and self.tail_block_index == self.block_count - 1
            and 0 <= self.endpoint_block_index < self.finite_block_count
            and self.marked_dimension == 2 * self.finite_block_count + 1
            and self.base_comparison_spectral_upper < 0.0
            and self.marked_majorant_gap_lower > 0.0
            and self.exterior_response_upper >= 0.0
            and self.base_comparison_spectrum_enclosed
            and self.marked_path_majorant_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_marked_block_projection_exterior_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbRectangularFrobeniusUpper:
    """Arb Frobenius upper bound for one binary64 rectangular block."""

    row_count: int
    column_count: int
    precision_bits: int
    frobenius_norm_upper: float
    binary64_inputs_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.row_count > 0
            and self.column_count > 0
            and math.isfinite(self.frobenius_norm_upper)
            and self.frobenius_norm_upper >= 0.0
            and self.binary64_inputs_enclosed
            and self.status
            == "chapter6_arb_rectangular_frobenius_upper_closed"
        )


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _block_norm_matrix(value: object, name: str) -> tuple[float, ...]:
    try:
        rows = tuple(tuple(row) for row in value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a two-by-two matrix") from error
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError(f"{name} must be a two-by-two matrix")
    return tuple(
        _nonnegative_real(entry, f"{name}[{row}][{column}]")
        for row, values in enumerate(rows)
        for column, entry in enumerate(values)
    )


def _symmetric_comparison_matrix(
    value: object,
    name: str,
    *,
    diagonal_may_be_negative: bool,
) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] < 2
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
        or not np.array_equal(matrix, matrix.T)
    ):
        raise ValueError(f"{name} must be a finite symmetric square matrix")
    off_diagonal = matrix - np.diag(np.diag(matrix))
    if np.any(off_diagonal < 0.0):
        raise ValueError(f"{name} off-diagonal entries must be nonnegative")
    if not diagonal_may_be_negative and np.any(np.diag(matrix) < 0.0):
        raise ValueError(f"{name} diagonal entries must be nonnegative")
    return matrix


def _marked_matrix(
    pp: Any,
    pq: Any,
    qp: Any,
    qq: Any,
    arb_mat: Any,
) -> Any:
    """Lift P/Q block bounds and remember whether a path has visited Q."""

    result = arb_mat(3, 3)
    result[0, 0] = pp
    result[1, 0] = qp
    result[1, 1] = qq
    result[1, 2] = qp
    result[2, 1] = pq
    result[2, 2] = pp
    return result


def _marked_multiblock_matrix(values: np.ndarray, arb_mat: Any) -> Any:
    """Mark visits to the final block while retaining all finite shells."""

    count = values.shape[0]
    finite = count - 1
    tail = finite
    marked_tail = finite
    visited_offset = finite + 1
    result = arb_mat(2 * finite + 1, 2 * finite + 1)

    for output in range(finite):
        for input_index in range(finite):
            value = chapter6_enclose_binary64(
                float(values[output, input_index])
            )
            result[output, input_index] = value
            result[
                visited_offset + output,
                visited_offset + input_index,
            ] = value
        result[marked_tail, output] = chapter6_enclose_binary64(
            float(values[tail, output])
        )
        result[marked_tail, visited_offset + output] = (
            chapter6_enclose_binary64(float(values[tail, output]))
        )
        result[visited_offset + output, marked_tail] = (
            chapter6_enclose_binary64(float(values[output, tail]))
        )
    result[marked_tail, marked_tail] = chapter6_enclose_binary64(
        float(values[tail, tail])
    )
    return result


def evaluate_chapter6_arb_rectangular_frobenius_upper(
    values: object,
    precision_bits: int = 128,
) -> Chapter6ArbRectangularFrobeniusUpper:
    """Enclose binary64 entries and bound their operator norm by Frobenius."""

    matrix = np.asarray(values, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError("values must be a finite nonempty rectangular matrix")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")

    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        squared = arb(0)
        inputs_enclosed = True
        for value in matrix.flat:
            ball = chapter6_enclose_binary64(float(value))
            squared += ball**2
            inputs_enclosed = bool(
                inputs_enclosed and ball.contains(float(value))
            )
        upper = math.nextafter(float(squared.sqrt().upper()), math.inf)
    finally:
        ctx.prec = previous

    closed = bool(
        inputs_enclosed and math.isfinite(upper) and upper >= 0.0
    )
    return Chapter6ArbRectangularFrobeniusUpper(
        row_count=matrix.shape[0],
        column_count=matrix.shape[1],
        precision_bits=int(precision_bits),
        frobenius_norm_upper=upper,
        binary64_inputs_enclosed=inputs_enclosed,
        status=(
            "chapter6_arb_rectangular_frobenius_upper_closed"
            if closed
            else "chapter6_arb_rectangular_frobenius_upper_not_closed"
        ),
    )


def evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_matrices: object,
    high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbMarkedBlockProjectionExteriorJet:
    """Retain a finite shell decomposition and mark visits to the last block."""

    base = _symmetric_comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    count = base.shape[0]
    finite = count - 1
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, int)
        or not 0 <= endpoint_block_index < finite
    ):
        raise ValueError("endpoint_block_index must select a finite block")
    try:
        raw_common = tuple(common_taylor_block_norm_matrices)
    except TypeError as error:
        raise TypeError(
            "common_taylor_block_norm_matrices must contain three matrices"
        ) from error
    if len(raw_common) != 3:
        raise ValueError(
            "common_taylor_block_norm_matrices must contain three matrices"
        )
    common = tuple(
        _symmetric_comparison_matrix(
            value,
            f"common_taylor_block_norm_matrices[{index}]",
            diagonal_may_be_negative=False,
        )
        for index, value in enumerate(raw_common)
    )
    high = _symmetric_comparison_matrix(
        high_block_norm_matrix,
        "high_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    if any(matrix.shape != base.shape for matrix in (*common, high)):
        raise ValueError("every block comparison matrix must have one shape")
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    density = _finite_real(molecular_density, "molecular_density")
    if activity <= 0.0 or density <= 0.0:
        raise ValueError("activity_prefactor and molecular_density must be positive")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")

    spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        base,
        precision_bits=precision_bits,
    )
    spectral_upper = spectral.maximum_eigenvalue_upper_bound
    if spectral_upper >= 0.0:
        raise ValueError("the marked block comparison semigroup must decay")
    gap = math.nextafter(-spectral_upper, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        blocks = (
            _marked_multiblock_matrix(base, arb_mat),
            *(
                _marked_multiblock_matrix(matrix, arb_mat)
                for matrix in common
            ),
        )
        high_direction = _marked_multiblock_matrix(high, arb_mat)
        output_row = finite + 1 + endpoint_block_index
        result = evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=high_direction,
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(density),
            spectral_gap_lower=gap,
            precision_bits=precision_bits,
            output_row=output_row,
            output_column=endpoint_block_index,
        )
        response = result.normalized_one_high_third_derivative_ball
        upper = math.nextafter(float(abs(response).upper()), math.inf)
    finally:
        ctx.prec = previous

    enclosed = bool(
        spectral.closed
        and result.closed
        and response.is_finite()
        and math.isfinite(upper)
        and upper >= 0.0
    )
    return Chapter6ArbMarkedBlockProjectionExteriorJet(
        block_count=count,
        finite_block_count=finite,
        tail_block_index=count - 1,
        endpoint_block_index=endpoint_block_index,
        marked_dimension=2 * finite + 1,
        precision_bits=int(precision_bits),
        base_comparison_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        exterior_response_ball=response,
        exterior_response_upper=upper,
        base_comparison_spectrum_enclosed=spectral.closed,
        marked_path_majorant_enclosed=enclosed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_marked_block_projection_exterior_jet_closed"
            if enclosed
            else "chapter6_arb_marked_block_projection_exterior_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_projection_exterior_one_high_jet(
    *,
    projected_spectral_upper: float,
    exterior_spectral_upper: float,
    base_cross_norm_upper: float,
    common_taylor_block_norms: object,
    high_block_norms: object,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorOneHighJet:
    """Bound correlated paths that leave one finite angular projection.

    The base generator is split into projected and exterior blocks. The
    three-state comparison system represents projected paths before visiting
    the exterior block, exterior paths, and projected paths after a visit.
    Its ``(visited projected, unvisited projected)`` entry therefore contains
    every contribution that crosses the angular cutoff at least once.

    ``common_taylor_block_norms`` contains the block-norm matrices for Taylor
    orders one through three. These are coefficient bounds, not derivative
    bounds.
    """

    projected = _finite_real(
        projected_spectral_upper,
        "projected_spectral_upper",
    )
    exterior = _finite_real(
        exterior_spectral_upper,
        "exterior_spectral_upper",
    )
    cross = _nonnegative_real(
        base_cross_norm_upper,
        "base_cross_norm_upper",
    )
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    density = _finite_real(molecular_density, "molecular_density")
    if activity <= 0.0 or density <= 0.0:
        raise ValueError("activity_prefactor and molecular_density must be positive")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    try:
        raw_common = tuple(common_taylor_block_norms)
    except TypeError as error:
        raise TypeError(
            "common_taylor_block_norms must contain three matrices"
        ) from error
    if len(raw_common) != 3:
        raise ValueError(
            "common_taylor_block_norms must contain orders one through three"
        )
    common = tuple(
        _block_norm_matrix(value, f"common_taylor_block_norms[{index}]")
        for index, value in enumerate(raw_common)
    )
    high = _block_norm_matrix(high_block_norms, "high_block_norms")

    discriminant = math.sqrt(
        (projected - exterior) ** 2 + 4.0 * cross**2
    )
    spectral_upper = math.nextafter(
        0.5 * (projected + exterior + discriminant),
        math.inf,
    )
    if spectral_upper >= 0.0:
        raise ValueError("the marked comparison semigroup must decay")
    gap = math.nextafter(-spectral_upper, 0.0)
    if gap <= 0.0:
        raise ValueError("the marked comparison gap must be positive")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        base = _marked_matrix(
            chapter6_enclose_binary64(projected),
            chapter6_enclose_binary64(cross),
            chapter6_enclose_binary64(cross),
            chapter6_enclose_binary64(exterior),
            arb_mat,
        )
        common_blocks = [base]
        for pp, pq, qp, qq in common:
            common_blocks.append(
                _marked_matrix(
                    chapter6_enclose_binary64(pp),
                    chapter6_enclose_binary64(pq),
                    chapter6_enclose_binary64(qp),
                    chapter6_enclose_binary64(qq),
                    arb_mat,
                )
            )
        high_direction = _marked_matrix(
            *(chapter6_enclose_binary64(value) for value in high),
            arb_mat,
        )
        result = evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=tuple(common_blocks),
            high_direction_ball=high_direction,
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(density),
            spectral_gap_lower=gap,
            precision_bits=precision_bits,
            output_row=2,
            output_column=0,
        )
        response = result.normalized_one_high_third_derivative_ball
        upper = math.nextafter(float(abs(response).upper()), math.inf)
    finally:
        ctx.prec = previous

    enclosed = bool(
        result.closed
        and response.is_finite()
        and math.isfinite(upper)
        and upper >= 0.0
    )
    return Chapter6ArbProjectionExteriorOneHighJet(
        precision_bits=int(precision_bits),
        projected_spectral_upper=projected,
        exterior_spectral_upper=exterior,
        base_cross_norm_upper=cross,
        marked_majorant_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        exterior_response_ball=response,
        exterior_response_upper=upper,
        marked_path_majorant_enclosed=enclosed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_one_high_jet_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_one_high_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_projection_exterior_one_high_tensor(
    *,
    projected_spectral_upper: float,
    exterior_spectral_upper: float,
    base_cross_norm_upper: float,
    common_taylor_block_norm_families: object,
    high_block_norms: object,
    activity_prefactor: float,
    molecular_density: float,
    frame: Chapter6SymmetricCubicFrame,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorOneHighTensor:
    """Reconstruct a cubic error tensor from marked directional bounds."""

    if not isinstance(frame, Chapter6SymmetricCubicFrame):
        raise TypeError("frame must be a Chapter6SymmetricCubicFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        common_families = tuple(common_taylor_block_norm_families)
    except TypeError as error:
        raise TypeError(
            "common_taylor_block_norm_families must be a sequence"
        ) from error
    if len(common_families) != frame.component_count:
        raise ValueError(
            "common_taylor_block_norm_families must match the cubic frame"
        )

    jets = tuple(
        evaluate_chapter6_arb_projection_exterior_one_high_jet(
            projected_spectral_upper=projected_spectral_upper,
            exterior_spectral_upper=exterior_spectral_upper,
            base_cross_norm_upper=base_cross_norm_upper,
            common_taylor_block_norms=common,
            high_block_norms=high_block_norms,
            activity_prefactor=activity_prefactor,
            molecular_density=molecular_density,
            precision_bits=precision_bits,
        )
        for common in common_families
    )
    every_jet = bool(
        len(jets) == frame.component_count and all(jet.closed for jet in jets)
    )

    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        homogeneous_uppers = tuple(
            chapter6_enclose_binary64(jet.exterior_response_upper)
            * arb(sum(entry * entry for entry in direction)).sqrt() ** 3
            for jet, direction in zip(jets, frame.directions)
        )
        component_uppers = []
        for inverse_row in frame.reconstruction_inverse:
            upper = arb(0)
            for coefficient, directional in zip(
                inverse_row,
                homogeneous_uppers,
            ):
                if coefficient.numerator:
                    upper += (
                        arb(abs(coefficient.numerator))
                        / arb(coefficient.denominator)
                        * directional
                    )
            component_uppers.append(upper)
        frobenius_squared = arb(0)
        for alpha, component in zip(
            frame.multi_indices,
            component_uppers,
        ):
            multiplicity = math.factorial(3) // math.prod(
                math.factorial(entry) for entry in alpha
            )
            frobenius_squared += multiplicity * component**2
        frobenius = math.nextafter(
            float(frobenius_squared.sqrt().upper()),
            math.inf,
        )
    finally:
        ctx.prec = previous

    embedded = math.nextafter(2.0 * frobenius, math.inf)
    maximum = math.nextafter(
        max(jet.exterior_response_upper for jet in jets),
        math.inf,
    )
    enclosed = bool(
        every_jet
        and math.isfinite(frobenius)
        and frobenius >= 0.0
        and math.isfinite(embedded)
        and embedded >= 2.0 * frobenius
        and math.isfinite(maximum)
        and maximum >= 0.0
    )
    return Chapter6ArbProjectionExteriorOneHighTensor(
        direction_count=frame.component_count,
        precision_bits=int(precision_bits),
        directional_jets=jets,
        fixed_slot_cubic_frobenius_upper=frobenius,
        embedded_fourth_frobenius_upper=embedded,
        maximum_directional_exterior_upper=maximum,
        every_directional_majorant_enclosed=every_jet,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_one_high_tensor_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_one_high_tensor_not_closed"
        ),
    )


def evaluate_chapter6_arb_cubic_magnitude_frobenius_upper(
    directional_upper_bounds: object,
    *,
    frame: Chapter6SymmetricCubicFrame,
    precision_bits: int = 128,
) -> float:
    """Reconstruct a cubic Frobenius bound from absolute directional bounds."""

    if not isinstance(frame, Chapter6SymmetricCubicFrame):
        raise TypeError("frame must be a Chapter6SymmetricCubicFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        raw_bounds = tuple(directional_upper_bounds)
    except TypeError as error:
        raise TypeError("directional_upper_bounds must be a sequence") from error
    if len(raw_bounds) != frame.component_count:
        raise ValueError("directional_upper_bounds must match the cubic frame")
    bounds = tuple(
        _nonnegative_real(value, f"directional_upper_bounds[{index}]")
        for index, value in enumerate(raw_bounds)
    )

    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        homogeneous = tuple(
            chapter6_enclose_binary64(bound)
            * arb(sum(entry * entry for entry in direction)).sqrt() ** 3
            for bound, direction in zip(bounds, frame.directions)
        )
        component_uppers = []
        for inverse_row in frame.reconstruction_inverse:
            upper = arb(0)
            for coefficient, directional in zip(inverse_row, homogeneous):
                if coefficient.numerator:
                    upper += (
                        arb(abs(coefficient.numerator))
                        / arb(coefficient.denominator)
                        * directional
                    )
            component_uppers.append(upper)
        squared = arb(0)
        for alpha, component in zip(frame.multi_indices, component_uppers):
            multiplicity = math.factorial(3) // math.prod(
                math.factorial(entry) for entry in alpha
            )
            squared += multiplicity * component**2
        upper = math.nextafter(float(squared.sqrt().upper()), math.inf)
    finally:
        ctx.prec = previous
    if not math.isfinite(upper) or upper < 0.0:
        raise RuntimeError("cubic magnitude reconstruction did not close")
    return upper
