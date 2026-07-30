"""Marked block-norm majorants for Chapter 6 angular projection errors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet_balls,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    evaluate_chapter6_arb_infinite_length_mass_jet,
)
from chromonic.chapter6_wlc_correlated_response import (
    Chapter6ArbCorrelatedTwoHighSecondJet,
    _arb_matrix_series_product,
    _arb_resolvent_series,
    evaluate_chapter6_arb_correlated_one_high_second_jet,
    evaluate_chapter6_arb_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_arb_sparse_ordered_exp import (
    evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    Chapter6SymmetricCubicFrame,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    Chapter6SymmetricQuadraticFrame,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    Chapter6SymmetricFourthFrame,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)
from chromonic.chapter6_wlc_length_moment_jet import (
    evaluate_chapter6_arb_length_moment_jet,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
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
    directional_jets: tuple[Any, ...]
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
class Chapter6ArbProjectionExteriorOneHighQuadraticTensor:
    """Quadratic reconstruction of a one-high cubic projection error."""

    direction_count: int
    precision_bits: int
    directional_jets: tuple[Chapter6ArbMarkedBlockProjectionExteriorJet, ...]
    fixed_slot_quadratic_frobenius_upper: float
    embedded_cubic_frobenius_upper: float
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
            and self.fixed_slot_quadratic_frobenius_upper >= 0.0
            and self.embedded_cubic_frobenius_upper
            >= math.sqrt(3.0) * self.fixed_slot_quadratic_frobenius_upper
            and self.every_directional_majorant_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == (
                "chapter6_arb_projection_exterior_one_high_"
                "quadratic_tensor_closed"
            )
        )


@dataclass(frozen=True)
class Chapter6ArbProjectionExteriorTwoHighSecondJet:
    """Fixed-mass two-high projection error with marked Schur algebra."""

    block_count: int
    finite_block_count: int
    tail_block_index: int
    endpoint_block_index: int
    marked_dimension: int
    precision_bits: int
    base_comparison_spectral_upper: float
    marked_majorant_gap_lower: float
    direct_tail_series_uppers: tuple[float, float, float]
    first_high_mass_tail_series_uppers: tuple[float, float, float]
    second_high_mass_tail_series_uppers: tuple[float, float, float]
    mass_susceptibility_tail_series_uppers: tuple[float, float, float]
    schur_correction_base_response_upper: float
    fixed_mass_base_response_upper: float
    schur_correction_second_derivative_upper: float
    fixed_mass_second_common_derivative_upper: float
    projected_mass_susceptibility_lower: float
    full_mass_susceptibility_lower: float
    every_marked_ordered_path_enclosed: bool
    schur_tail_algebra_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.block_count == self.finite_block_count + 1
            and self.tail_block_index == self.block_count - 1
            and self.marked_dimension == 2 * self.finite_block_count + 1
            and self.marked_majorant_gap_lower > 0.0
            and self.projected_mass_susceptibility_lower > 0.0
            and self.full_mass_susceptibility_lower > 0.0
            and self.schur_correction_base_response_upper >= 0.0
            and self.fixed_mass_base_response_upper
            >= self.schur_correction_base_response_upper
            and self.schur_correction_second_derivative_upper >= 0.0
            and self.fixed_mass_second_common_derivative_upper
            >= self.schur_correction_second_derivative_upper
            and self.every_marked_ordered_path_enclosed
            and self.schur_tail_algebra_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_projection_exterior_two_high_second_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbProjectionExteriorTwoHighQuadraticTensor:
    """Quadratic reconstruction of the fixed-mass two-high tail."""

    direction_count: int
    precision_bits: int
    directional_jets: tuple[
        Chapter6ArbProjectionExteriorTwoHighSecondJet,
        ...,
    ]
    fixed_slot_quadratic_frobenius_upper: float
    maximum_base_response_exterior_upper: float
    maximum_directional_exterior_upper: float
    every_directional_schur_tail_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_count == len(self.directional_jets)
            and self.fixed_slot_quadratic_frobenius_upper >= 0.0
            and self.maximum_base_response_exterior_upper >= 0.0
            and self.maximum_directional_exterior_upper >= 0.0
            and self.every_directional_schur_tail_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == (
                "chapter6_arb_projection_exterior_two_high_"
                "quadratic_tensor_closed"
            )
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
class Chapter6ArbMarkedBlockProjectionExteriorCommonJet:
    """Common fourth response from paths visiting the omitted angular block."""

    order: int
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
    exterior_mass_coefficient_balls: tuple[Any, ...]
    exterior_mass_coefficient_uppers: tuple[float, ...]
    exterior_susceptibility_ball: Any
    exterior_susceptibility_upper: float
    base_comparison_spectrum_enclosed: bool
    marked_common_paths_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 4
            and self.block_count == self.finite_block_count + 1
            and self.tail_block_index == self.block_count - 1
            and 0 <= self.endpoint_block_index < self.finite_block_count
            and self.marked_dimension == 2 * self.finite_block_count + 1
            and self.base_comparison_spectral_upper < 0.0
            and self.marked_majorant_gap_lower > 0.0
            and self.exterior_response_upper >= 0.0
            and len(self.exterior_mass_coefficient_balls) == 5
            and len(self.exterior_mass_coefficient_uppers) == 5
            and all(value >= 0.0 for value in self.exterior_mass_coefficient_uppers)
            and self.exterior_susceptibility_upper >= 0.0
            and self.base_comparison_spectrum_enclosed
            and self.marked_common_paths_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_marked_block_projection_exterior_common_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbMarkedCoefficientPerturbationJet:
    """Response difference caused by one bounded scalar coefficient path."""

    order: int
    block_count: int
    endpoint_block_index: int
    marked_dimension: int
    precision_bits: int
    common_spectral_upper: float
    perturbed_spectral_upper: float
    perturbed_spectral_gap_lower: float
    perturbation_coefficient_uppers: tuple[float, ...]
    aggregate_difference_coefficient_balls: tuple[Any, ...]
    aggregate_difference_coefficient_uppers: tuple[float, ...]
    mass_difference_coefficient_balls: tuple[Any, ...]
    mass_difference_coefficient_uppers: tuple[float, ...]
    normalized_fixed_mass_difference_ball: Any
    normalized_fixed_mass_difference_upper: float
    marked_perturbation_paths_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 4
            and self.block_count >= 1
            and 0 <= self.endpoint_block_index < self.block_count
            and self.marked_dimension == 2 * self.block_count
            and self.common_spectral_upper < 0.0
            and self.perturbed_spectral_upper < 0.0
            and self.perturbed_spectral_gap_lower > 0.0
            and len(self.perturbation_coefficient_uppers) == 5
            and len(self.aggregate_difference_coefficient_balls) == 5
            and len(self.aggregate_difference_coefficient_uppers) == 5
            and len(self.mass_difference_coefficient_balls) == 5
            and len(self.mass_difference_coefficient_uppers) == 5
            and all(value >= 0.0 for value in self.perturbation_coefficient_uppers)
            and all(
                value >= 0.0
                for value in self.aggregate_difference_coefficient_uppers
            )
            and all(
                value >= 0.0
                for value in self.mass_difference_coefficient_uppers
            )
            and self.normalized_fixed_mass_difference_upper >= 0.0
            and self.marked_perturbation_paths_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_marked_coefficient_perturbation_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbMarkedBlockDepartureJet:
    """Response from every path that leaves one protected angular block."""

    block_count: int
    endpoint_block_index: int
    marked_dimension: int
    precision_bits: int
    base_comparison_spectral_upper: float
    marked_majorant_gap_lower: float
    departure_response_ball: Any
    departure_response_upper: float
    base_comparison_spectrum_enclosed: bool
    every_departure_path_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.block_count >= 2
            and 0 <= self.endpoint_block_index < self.block_count
            and self.marked_dimension == self.block_count + 1
            and self.base_comparison_spectral_upper < 0.0
            and self.marked_majorant_gap_lower > 0.0
            and self.departure_response_upper >= 0.0
            and self.base_comparison_spectrum_enclosed
            and self.every_departure_path_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_marked_block_departure_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbFixedMassMultiplierMajorant:
    """Positive block majorant for fixed-mass multiplier coefficients."""

    order: int
    block_count: int
    precision_bits: int
    base_comparison_spectral_upper: float
    spectral_gap_lower: float
    molecular_density: float
    susceptibility_lower: float
    known_mass_coefficient_uppers: tuple[float, ...]
    multiplier_coefficient_uppers: tuple[float, ...]
    multiplier_derivative_uppers: tuple[float, ...]
    normalized_fourth_response_upper: float
    every_mass_jet_enclosed: bool
    fixed_mass_multiplier_majorant_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 4
            and self.block_count >= 2
            and self.base_comparison_spectral_upper < 0.0
            and self.spectral_gap_lower > 0.0
            and self.susceptibility_lower > 0.0
            and self.molecular_density > 0.0
            and len(self.known_mass_coefficient_uppers) == 4
            and len(self.multiplier_coefficient_uppers) == 4
            and len(self.multiplier_derivative_uppers) == 4
            and all(value >= 0.0 for value in self.known_mass_coefficient_uppers)
            and all(value >= 0.0 for value in self.multiplier_coefficient_uppers)
            and all(value >= 0.0 for value in self.multiplier_derivative_uppers)
            and self.normalized_fourth_response_upper >= 0.0
            and self.every_mass_jet_enclosed
            and self.fixed_mass_multiplier_majorant_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_fixed_mass_multiplier_majorant_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbMarkedDepartureAggregateMassJet:
    """All-length coefficient bounds for paths leaving one protected block."""

    order: int
    block_count: int
    endpoint_block_index: int
    marked_dimension: int
    marker_kind: str
    precision_bits: int
    base_comparison_spectral_upper: float
    marked_majorant_gap_lower: float
    aggregate_coefficient_balls: tuple[Any, ...]
    mass_coefficient_balls: tuple[Any, ...]
    aggregate_coefficient_upper_bounds: tuple[float, ...]
    mass_coefficient_upper_bounds: tuple[float, ...]
    length_moment_coefficient_balls: tuple[tuple[Any, ...], ...]
    length_moment_coefficient_upper_bounds: tuple[
        tuple[float, ...],
        ...,
    ]
    base_comparison_spectrum_enclosed: bool
    every_departure_path_enclosed: bool
    infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            1 <= self.order <= 4
            and self.block_count >= 2
            and 0 <= self.endpoint_block_index < self.block_count
            and (
                (
                    self.marker_kind == "departure"
                    and self.marked_dimension == self.block_count + 1
                )
                or (
                    self.marker_kind == "final_block"
                    and self.endpoint_block_index < self.block_count - 1
                    and self.marked_dimension == 2 * self.block_count - 1
                )
            )
            and self.precision_bits >= 64
            and self.base_comparison_spectral_upper < 0.0
            and self.marked_majorant_gap_lower > 0.0
            and len(self.aggregate_coefficient_balls) == self.order + 1
            and len(self.mass_coefficient_balls) == self.order + 1
            and len(self.aggregate_coefficient_upper_bounds) == self.order + 1
            and len(self.mass_coefficient_upper_bounds) == self.order + 1
            and len(self.length_moment_coefficient_balls) == 6
            and len(self.length_moment_coefficient_upper_bounds) == 6
            and all(
                len(coefficients) == self.order + 1
                for coefficients in (
                    *self.length_moment_coefficient_balls,
                    *self.length_moment_coefficient_upper_bounds,
                )
            )
            and self.length_moment_coefficient_balls[0]
            == self.aggregate_coefficient_balls
            and self.length_moment_coefficient_balls[1]
            == self.mass_coefficient_balls
            and self.length_moment_coefficient_upper_bounds[0]
            == self.aggregate_coefficient_upper_bounds
            and self.length_moment_coefficient_upper_bounds[1]
            == self.mass_coefficient_upper_bounds
            and all(
                math.isfinite(value) and value >= 0.0
                for value in (
                    *self.aggregate_coefficient_upper_bounds,
                    *self.mass_coefficient_upper_bounds,
                    *(
                        value
                        for coefficients in (
                            self.length_moment_coefficient_upper_bounds
                        )
                        for value in coefficients
                    ),
                )
            )
            and self.base_comparison_spectrum_enclosed
            and self.every_departure_path_enclosed
            and self.infinite_length_sum_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == (
                "chapter6_arb_marked_departure_aggregate_mass_jet_closed"
                if self.marker_kind == "departure"
                else "chapter6_arb_marked_tail_aggregate_mass_jet_closed"
            )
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


@dataclass(frozen=True)
class Chapter6StructuredSourceTailShellBound:
    """Gaunt-localized stationary-source tail over low/buffer/tail shells."""

    source_maximum_degree: int
    buffer_maximum_degree: int
    explicit_tail_terminal_degree: int
    finite_audit_degree: int
    molecular_density: float
    angular_excluded_scale: float
    explicit_source_degrees: np.ndarray
    explicit_coefficient_bounds: np.ndarray
    remainder_linf_upper: float
    full_tail_linf_upper: float
    shell_operator_norm_upper: np.ndarray
    every_finite_block_norm_enclosed: bool
    gaunt_selection_rules_consumed: bool
    structured_source_tail_coupling_enclosed: bool
    continuum_source_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        matrix = np.asarray(self.shell_operator_norm_upper, dtype=float)
        return bool(
            self.source_maximum_degree >= 2
            and self.source_maximum_degree % 2 == 0
            and self.buffer_maximum_degree > self.source_maximum_degree
            and self.buffer_maximum_degree % 2 == 0
            and self.explicit_tail_terminal_degree
            >= 2 * self.buffer_maximum_degree
            and self.explicit_tail_terminal_degree % 2 == 0
            and self.finite_audit_degree
            == (
                self.buffer_maximum_degree
                + self.explicit_tail_terminal_degree
            )
            and matrix.shape == (3, 3)
            and np.array_equal(matrix, matrix.T)
            and np.all(np.isfinite(matrix))
            and np.all(matrix >= 0.0)
            and self.every_finite_block_norm_enclosed
            and self.gaunt_selection_rules_consumed
            and self.structured_source_tail_coupling_enclosed
            and not self.continuum_source_enclosed
            and self.status
            == "chapter6_structured_source_tail_shell_bound_closed"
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


def _marked_coefficient_perturbation_matrix(
    common_values: np.ndarray,
    perturbation_upper: float,
    arb_mat: Any,
) -> Any:
    """Mark the first scalar perturbation while retaining later perturbations."""

    count = common_values.shape[0]
    result = arb_mat(2 * count, 2 * count)
    perturbation = chapter6_enclose_binary64(perturbation_upper)
    for output in range(count):
        for input_index in range(count):
            common = chapter6_enclose_binary64(
                float(common_values[output, input_index])
            )
            result[output, input_index] = common
            result[count + output, count + input_index] = common
        result[count + output, output] = perturbation
        result[count + output, count + output] += perturbation
    return result


def _marked_departure_matrix(
    values: np.ndarray,
    endpoint_block_index: int,
    arb_mat: Any,
) -> Any:
    """Mark the first transition out of one protected endpoint block."""

    count = values.shape[0]
    endpoint = endpoint_block_index
    visited_offset = 1
    result = arb_mat(count + 1, count + 1)
    result[0, 0] = chapter6_enclose_binary64(
        float(values[endpoint, endpoint])
    )
    for output in range(count):
        if output != endpoint:
            result[visited_offset + output, 0] = chapter6_enclose_binary64(
                float(values[output, endpoint])
            )
        for input_index in range(count):
            result[
                visited_offset + output,
                visited_offset + input_index,
            ] = chapter6_enclose_binary64(
                float(values[output, input_index])
            )
    return result


def _arb_identity_matrix(size: int, arb: Any, arb_mat: Any) -> Any:
    identity = arb_mat(size, size)
    for index in range(size):
        identity[index, index] = arb(1)
    return identity


def evaluate_chapter6_arb_marked_departure_aggregate_mass_jet(
    *,
    base_comparison_matrix: object,
    direction_block_norm_matrix: object,
    multiplier_coefficient_absolute_uppers: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    precision_bits: int = 128,
    mark_final_block_only: bool = False,
) -> Chapter6ArbMarkedDepartureAggregateMassJet:
    """Bound aggregate and mass jets from every path leaving one block.

    The base matrix is a Metzler block comparison for the shifted generator.
    The direction matrix contains block operator-norm bounds. Higher generator
    coefficients are scalar fixed-mass multiplier bounds. The marked lift
    records the first departure from ``endpoint_block_index``; its returning
    matrix element therefore contains exactly the projection error paths.
    """

    base = _symmetric_comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    direction = _symmetric_comparison_matrix(
        direction_block_norm_matrix,
        "direction_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    if direction.shape != base.shape:
        raise ValueError("base and direction block matrices must have one shape")
    base = np.nextafter(base, math.inf)
    direction = np.nextafter(direction, math.inf)
    count = base.shape[0]
    if not isinstance(mark_final_block_only, bool):
        raise TypeError("mark_final_block_only must be boolean")
    maximum_endpoint = count - 1 if mark_final_block_only else count
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, int)
        or not 0 <= endpoint_block_index < maximum_endpoint
    ):
        raise ValueError("endpoint_block_index must select one block")
    if isinstance(multiplier_coefficient_absolute_uppers, (str, bytes)):
        raise TypeError(
            "multiplier_coefficient_absolute_uppers must be a sequence"
        )
    try:
        multiplier = tuple(multiplier_coefficient_absolute_uppers)
    except TypeError as error:
        raise TypeError(
            "multiplier_coefficient_absolute_uppers must be a sequence"
        ) from error
    if not 1 <= len(multiplier) <= 4:
        raise ValueError(
            "multiplier_coefficient_absolute_uppers must contain "
            "orders one through four"
        )
    multiplier_bounds = tuple(
        math.nextafter(
            _nonnegative_real(
                value,
                f"multiplier_coefficient_absolute_uppers[{index}]",
            ),
            math.inf,
        )
        for index, value in enumerate(multiplier)
    )
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    if activity <= 0.0:
        raise ValueError("activity_prefactor must be positive")
    activity = math.nextafter(activity, math.inf)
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
    spectral_upper = max(
        spectral.maximum_eigenvalue_upper_bound,
        float(base[endpoint_block_index, endpoint_block_index]),
    )
    if spectral_upper >= 0.0:
        raise ValueError("the marked departure comparison must decay")
    gap = math.nextafter(-spectral_upper, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        if mark_final_block_only:
            marked_base = _marked_multiblock_matrix(base, arb_mat)
            marked_direction = _marked_multiblock_matrix(
                direction,
                arb_mat,
            )
            marked_size = 2 * count - 1
            output = count + endpoint_block_index
            marker_kind = "final_block"
        else:
            marked_base = _marked_departure_matrix(
                base,
                endpoint_block_index,
                arb_mat,
            )
            marked_direction = _marked_departure_matrix(
                direction,
                endpoint_block_index,
                arb_mat,
            )
            marked_size = count + 1
            output = 1 + endpoint_block_index
            marker_kind = "departure"
        identity = _arb_identity_matrix(marked_size, arb, arb_mat)
        coefficient_blocks = [marked_base]
        for order, bound in enumerate(multiplier_bounds, start=1):
            coefficient = identity * chapter6_enclose_binary64(bound)
            if order == 1:
                coefficient += marked_direction
            coefficient_blocks.append(coefficient)

        moments = evaluate_chapter6_arb_length_moment_jet(
            generator_coefficient_blocks=tuple(coefficient_blocks),
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_length_moment=5,
            output_row=output,
            output_column=0,
            precision_bits=precision_bits,
        )
        moment_balls = moments.length_moment_coefficient_balls
        aggregate_balls = moment_balls[0]
        mass_balls = moment_balls[1]

        def outward_upper(value: Any) -> float:
            upper = float(abs(value).upper())
            allowance = (
                4096.0
                * np.finfo(float).eps
                * max(1.0, upper)
                * marked_size
                * (len(multiplier_bounds) + 1)
            )
            return math.nextafter(upper + allowance, math.inf)

        moment_uppers = tuple(
            tuple(outward_upper(value) for value in coefficients)
            for coefficients in moment_balls
        )
        aggregate_uppers = moment_uppers[0]
        mass_uppers = moment_uppers[1]
        entries_finite = bool(
            moments.closed
            and all(
                value.is_finite()
                for coefficients in moment_balls
                for value in coefficients
            )
        )
    finally:
        ctx.prec = previous

    spectral_radius_upper = math.nextafter(math.exp(-gap), math.inf)
    infinite = bool(entries_finite and 0.0 < spectral_radius_upper < 1.0)
    enclosed = bool(
        spectral.closed
        and entries_finite
        and infinite
        and all(
            math.isfinite(value) and value >= 0.0
            for value in (*aggregate_uppers, *mass_uppers)
        )
    )
    return Chapter6ArbMarkedDepartureAggregateMassJet(
        order=len(multiplier_bounds),
        block_count=count,
        endpoint_block_index=endpoint_block_index,
        marked_dimension=marked_size,
        marker_kind=marker_kind,
        precision_bits=int(precision_bits),
        base_comparison_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        aggregate_coefficient_balls=aggregate_balls,
        mass_coefficient_balls=mass_balls,
        aggregate_coefficient_upper_bounds=aggregate_uppers,
        mass_coefficient_upper_bounds=mass_uppers,
        length_moment_coefficient_balls=moment_balls,
        length_moment_coefficient_upper_bounds=moment_uppers,
        base_comparison_spectrum_enclosed=spectral.closed,
        every_departure_path_enclosed=enclosed,
        infinite_length_sum_certified=infinite,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            (
                "chapter6_arb_marked_departure_aggregate_mass_jet_closed"
                if marker_kind == "departure"
                else "chapter6_arb_marked_tail_aggregate_mass_jet_closed"
            )
            if enclosed
            else (
                "chapter6_arb_marked_departure_aggregate_mass_jet_open"
                if marker_kind == "departure"
                else "chapter6_arb_marked_tail_aggregate_mass_jet_open"
            )
        ),
    )


def evaluate_chapter6_arb_marked_tail_aggregate_mass_jet(
    *,
    base_comparison_matrix: object,
    direction_block_norm_matrix: object,
    multiplier_coefficient_absolute_uppers: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    precision_bits: int = 128,
) -> Chapter6ArbMarkedDepartureAggregateMassJet:
    """Bound paths that visit the final block and return to one finite block."""

    return evaluate_chapter6_arb_marked_departure_aggregate_mass_jet(
        base_comparison_matrix=base_comparison_matrix,
        direction_block_norm_matrix=direction_block_norm_matrix,
        multiplier_coefficient_absolute_uppers=(
            multiplier_coefficient_absolute_uppers
        ),
        endpoint_block_index=endpoint_block_index,
        activity_prefactor=activity_prefactor,
        precision_bits=precision_bits,
        mark_final_block_only=True,
    )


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


def evaluate_chapter6_arb_fixed_mass_multiplier_majorant(
    *,
    base_comparison_matrix: object,
    physical_direction_block_norm_matrix: object,
    activity_prefactor: float,
    molecular_density: float,
    susceptibility_lower: float,
    precision_bits: int = 128,
) -> Chapter6ArbFixedMassMultiplierMajorant:
    """Recursively majorize the multiplier Taylor coefficients through order 4.

    At coefficient order ``k``, the mass equation is affine in the unknown
    multiplier coefficient.  The positive block jet is evaluated with that
    coefficient set to zero and all lower-order multiplier bounds already
    inserted.  Division by a separately certified susceptibility lower bound
    then closes the next coefficient.
    """

    base = _symmetric_comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    physical = _symmetric_comparison_matrix(
        physical_direction_block_norm_matrix,
        "physical_direction_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    if physical.shape != base.shape:
        raise ValueError("physical direction and base matrices must have one shape")
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    density = _finite_real(molecular_density, "molecular_density")
    if density <= 0.0:
        raise ValueError("molecular_density must be positive")
    susceptibility = _finite_real(
        susceptibility_lower,
        "susceptibility_lower",
    )
    if susceptibility <= 0.0:
        raise ValueError("susceptibility_lower must be positive")
    if activity <= 0.0:
        raise ValueError("activity_prefactor must be positive")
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
        raise ValueError("the fixed-mass comparison semigroup must decay")
    gap = math.nextafter(-spectral_upper, 0.0)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    known_uppers = []
    multiplier_uppers = []
    mass_jets = []
    coefficient_matrices = [
        np.asarray(physical, dtype=float).copy(),
        *[np.zeros_like(base) for _ in range(3)],
    ]
    try:
        ctx.prec = int(precision_bits)
        activity_ball = chapter6_enclose_binary64(activity)
        for order in range(1, 5):
            generator_blocks = tuple(
                _arb_matrix_from_binary64(matrix, arb_mat)
                for matrix in (base, *coefficient_matrices[:order])
            )
            exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
                generator_blocks,
                contour_length_ball=arb(1),
                precision_bits=precision_bits,
            )
            mass = evaluate_chapter6_arb_infinite_length_mass_jet(
                exponential.coefficient_blocks,
                activity_ball=activity_ball,
                spectral_gap_lower=gap,
            )
            known = math.nextafter(
                float(abs(mass.mass_coefficient_balls[order]).upper()),
                math.inf,
            )
            multiplier = math.nextafter(known / susceptibility, math.inf)
            known_uppers.append(known)
            multiplier_uppers.append(multiplier)
            mass_jets.append((exponential, mass))
            coefficient_matrices[order - 1][
                np.diag_indices_from(coefficient_matrices[order - 1])
            ] += multiplier
        final_generator_blocks = tuple(
            _arb_matrix_from_binary64(matrix, arb_mat)
            for matrix in (base, *coefficient_matrices)
        )
        final_exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            final_generator_blocks,
            contour_length_ball=arb(1),
            precision_bits=precision_bits,
        )
        final_mass = evaluate_chapter6_arb_infinite_length_mass_jet(
            final_exponential.coefficient_blocks,
            activity_ball=activity_ball,
            spectral_gap_lower=gap,
        )
        density_ball = chapter6_enclose_binary64(density)
        normalized_fourth = (
            math.factorial(4)
            * (
                final_mass.aggregate_coefficient_balls[4]
                + density_ball * chapter6_enclose_binary64(
                    multiplier_uppers[3]
                )
            )
            / density_ball
        )
        normalized_fourth_upper = math.nextafter(
            float(abs(normalized_fourth).upper()),
            math.inf,
        )
    finally:
        ctx.prec = previous

    derivatives = tuple(
        math.nextafter(math.factorial(order) * coefficient, math.inf)
        for order, coefficient in enumerate(multiplier_uppers, start=1)
    )
    every_mass = bool(
        spectral.closed
        and len(mass_jets) == 4
        and all(exponential.closed and mass.closed for exponential, mass in mass_jets)
        and final_exponential.closed
        and final_mass.closed
    )
    enclosed = bool(
        every_mass
        and all(math.isfinite(value) for value in (*known_uppers, *multiplier_uppers))
    )
    return Chapter6ArbFixedMassMultiplierMajorant(
        order=4,
        block_count=base.shape[0],
        precision_bits=int(precision_bits),
        base_comparison_spectral_upper=spectral_upper,
        spectral_gap_lower=gap,
        molecular_density=density,
        susceptibility_lower=susceptibility,
        known_mass_coefficient_uppers=tuple(known_uppers),
        multiplier_coefficient_uppers=tuple(multiplier_uppers),
        multiplier_derivative_uppers=derivatives,
        normalized_fourth_response_upper=normalized_fourth_upper,
        every_mass_jet_enclosed=every_mass,
        fixed_mass_multiplier_majorant_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_fixed_mass_multiplier_majorant_enclosed"
            if enclosed
            else "chapter6_arb_fixed_mass_multiplier_majorant_open"
        ),
    )


def evaluate_chapter6_structured_source_tail_shell_bound(
    *,
    molecular_density: float,
    angular_excluded_scale: float,
    source_maximum_degree: int = 60,
    buffer_maximum_degree: int = 120,
    explicit_tail_terminal_degree: int = 240,
    precision_bits: int = 128,
) -> Chapter6StructuredSourceTailShellBound:
    """Bound stationary source modes above a low shell without erasing bandwidth.

    The explicit source tail is retained through a degree at least twice the
    buffer cutoff.  Gaunt triangle selection then excludes the remaining
    analytic source tail from the low--low, low--buffer, and buffer--buffer
    blocks.  Only blocks touching the infinite tail shell receive the scalar
    remainder.
    """

    density = _finite_real(molecular_density, "molecular_density")
    excluded = _finite_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    if density <= 0.0 or excluded <= 0.0:
        raise ValueError(
            "molecular_density and angular_excluded_scale must be positive"
        )
    for value, name, minimum in (
        (source_maximum_degree, "source_maximum_degree", 2),
        (buffer_maximum_degree, "buffer_maximum_degree", 4),
        (
            explicit_tail_terminal_degree,
            "explicit_tail_terminal_degree",
            6,
        ),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
            or value % 2
        ):
            raise ValueError(f"{name} must be a positive even integer")
    if buffer_maximum_degree <= source_maximum_degree:
        raise ValueError(
            "buffer_maximum_degree must exceed source_maximum_degree"
        )
    if explicit_tail_terminal_degree < 2 * buffer_maximum_degree:
        raise ValueError(
            "explicit_tail_terminal_degree must reach twice the buffer cutoff"
        )

    finite_degree = (
        buffer_maximum_degree + explicit_tail_terminal_degree
    )
    basis = even_legendre_wlc_basis(
        finite_degree,
        8 * finite_degree + 8,
    )
    degrees = np.arange(
        source_maximum_degree + 2,
        explicit_tail_terminal_degree + 1,
        2,
        dtype=int,
    )
    prefactor = math.nextafter(2.0 * excluded * density, math.inf)
    coefficient_bounds = np.asarray(
        [
            math.nextafter(
                prefactor
                * -chapter6_onsager_even_eigenvalue_closed_form(int(degree))
                * math.sqrt(2.0 * degree + 1.0),
                math.inf,
            )
            for degree in degrees
        ],
        dtype=float,
    )
    first_index = (source_maximum_degree + 2) // 2
    last_index = explicit_tail_terminal_degree // 2 + 1
    entrywise = np.einsum(
        "k,kij->ij",
        coefficient_bounds,
        np.abs(basis.gaunt_tensors[first_index:last_index]),
        optimize=True,
    )
    cuts = (
        0,
        source_maximum_degree // 2 + 1,
        buffer_maximum_degree // 2 + 1,
        finite_degree // 2 + 1,
    )
    shell = np.zeros((3, 3), dtype=float)
    every_block = True
    for row in range(3):
        for column in range(row, 3):
            result = evaluate_chapter6_arb_rectangular_frobenius_upper(
                entrywise[
                    cuts[row]:cuts[row + 1],
                    cuts[column]:cuts[column + 1],
                ],
                precision_bits=precision_bits,
            )
            shell[row, column] = shell[column, row] = (
                result.frobenius_norm_upper
            )
            every_block = bool(every_block and result.closed)

    remainder = chapter6_axisymmetric_source_tail_bound(
        explicit_tail_terminal_degree,
        density,
        excluded,
    )
    full_tail = chapter6_axisymmetric_source_tail_bound(
        source_maximum_degree,
        density,
        excluded,
    )
    shell[0, 2] = shell[2, 0] = math.nextafter(
        shell[0, 2] + remainder.field_linf_tail_bound,
        math.inf,
    )
    shell[1, 2] = shell[2, 1] = math.nextafter(
        shell[1, 2] + remainder.field_linf_tail_bound,
        math.inf,
    )
    shell[2, 2] = math.nextafter(
        full_tail.field_linf_tail_bound,
        math.inf,
    )
    selection = bool(
        remainder.closed
        and full_tail.closed
        and explicit_tail_terminal_degree >= 2 * buffer_maximum_degree
        and finite_degree
        >= buffer_maximum_degree + explicit_tail_terminal_degree
    )
    enclosed = bool(
        every_block
        and selection
        and np.all(np.isfinite(shell))
        and np.all(shell >= 0.0)
    )
    return Chapter6StructuredSourceTailShellBound(
        source_maximum_degree=source_maximum_degree,
        buffer_maximum_degree=buffer_maximum_degree,
        explicit_tail_terminal_degree=explicit_tail_terminal_degree,
        finite_audit_degree=finite_degree,
        molecular_density=density,
        angular_excluded_scale=excluded,
        explicit_source_degrees=degrees,
        explicit_coefficient_bounds=coefficient_bounds,
        remainder_linf_upper=remainder.field_linf_tail_bound,
        full_tail_linf_upper=full_tail.field_linf_tail_bound,
        shell_operator_norm_upper=shell,
        every_finite_block_norm_enclosed=every_block,
        gaunt_selection_rules_consumed=selection,
        structured_source_tail_coupling_enclosed=enclosed,
        continuum_source_enclosed=False,
        status=(
            "chapter6_structured_source_tail_shell_bound_closed"
            if enclosed
            else "chapter6_structured_source_tail_shell_bound_not_closed"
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


def evaluate_chapter6_arb_marked_block_projection_exterior_one_high_second_jet(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_matrices: object,
    high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbMarkedBlockProjectionExteriorJet:
    """Retain finite shells and bound ``D_hD_f^2F`` paths visiting the tail."""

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
            "common_taylor_block_norm_matrices must contain two matrices"
        ) from error
    if len(raw_common) != 2:
        raise ValueError(
            "common_taylor_block_norm_matrices must contain two matrices"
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
        result = evaluate_chapter6_arb_correlated_one_high_second_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=high_direction,
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(density),
            spectral_gap_lower=gap,
            precision_bits=precision_bits,
            output_row=output_row,
            output_column=endpoint_block_index,
        )
        response = result.normalized_one_high_second_derivative_ball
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


def evaluate_chapter6_arb_marked_block_projection_exterior_two_high_second_jet(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_matrices: object,
    first_high_block_norm_matrix: object,
    second_high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    projected_jet: Chapter6ArbCorrelatedTwoHighSecondJet,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorTwoHighSecondJet:
    """Bound the fixed-mass two-high response omitted by a finite projection.

    The marked comparison system encloses the projection error separately for
    all four scalar series in the fixed-mass Schur complement.  The nonlinear
    quotient error is then propagated with positive Arb series algebra; it is
    not approximated by applying a Schur complement to the marked functional.
    """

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
            "common_taylor_block_norm_matrices must contain two matrices"
        ) from error
    if len(raw_common) != 2:
        raise ValueError(
            "common_taylor_block_norm_matrices must contain two matrices"
        )
    common = tuple(
        _symmetric_comparison_matrix(
            value,
            f"common_taylor_block_norm_matrices[{index}]",
            diagonal_may_be_negative=False,
        )
        for index, value in enumerate(raw_common)
    )
    first_high = _symmetric_comparison_matrix(
        first_high_block_norm_matrix,
        "first_high_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    second_high = _symmetric_comparison_matrix(
        second_high_block_norm_matrix,
        "second_high_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    if any(
        matrix.shape != base.shape
        for matrix in (*common, first_high, second_high)
    ):
        raise ValueError("every block comparison matrix must have one shape")
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    density = _finite_real(molecular_density, "molecular_density")
    if activity <= 0.0 or density <= 0.0:
        raise ValueError("activity_prefactor and molecular_density must be positive")
    if not isinstance(projected_jet, Chapter6ArbCorrelatedTwoHighSecondJet):
        raise TypeError(
            "projected_jet must be a Chapter6ArbCorrelatedTwoHighSecondJet"
        )
    if not projected_jet.closed:
        raise ValueError("projected_jet must be closed")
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
        first_direction = _marked_multiblock_matrix(first_high, arb_mat)
        second_direction = _marked_multiblock_matrix(second_high, arb_mat)
        mass_values = np.eye(count, dtype=float)
        mass_direction = _marked_multiblock_matrix(mass_values, arb_mat)
        output_row = finite + 1 + endpoint_block_index
        output_column = endpoint_block_index
        scale = (
            chapter6_enclose_binary64(activity)
            / chapter6_enclose_binary64(density)
        )

        def ordered_series(first: Any, second: Any):
            return (
                evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
                    common_generator_coefficient_blocks=blocks,
                    first_direction_ball=first,
                    second_direction_ball=second,
                    precision_bits=precision_bits,
                    output_row=output_row,
                    output_column=output_column,
                )
            )

        def symmetric_tail_series(
            first: Any,
            second: Any,
            *,
            identical_insertions: bool = False,
        ) -> tuple[tuple[Any, Any, Any], bool]:
            forward = ordered_series(first, second)
            if identical_insertions:
                return (
                    tuple(2 * scale * value for value in forward.aggregate_series),
                    forward.closed,
                )
            reverse = ordered_series(second, first)
            return (
                tuple(
                    scale * (left + right)
                    for left, right in zip(
                        forward.aggregate_series,
                        reverse.aggregate_series,
                    )
                ),
                bool(forward.closed and reverse.closed),
            )

        direct_tail, direct_closed = symmetric_tail_series(
            first_direction,
            second_direction,
        )
        first_mass_tail, first_mass_closed = symmetric_tail_series(
            first_direction,
            mass_direction,
        )
        second_mass_tail, second_mass_closed = symmetric_tail_series(
            second_direction,
            mass_direction,
        )
        susceptibility_tail, susceptibility_closed = symmetric_tail_series(
            mass_direction,
            mass_direction,
            identical_insertions=True,
        )

        def absolute_upper_series(values):
            return tuple(arb(abs(value).upper()) for value in values)

        def convolution(first, second):
            return tuple(
                sum(
                    (
                        first[index] * second[order - index]
                        for index in range(order + 1)
                    ),
                    arb(0),
                )
                for order in range(3)
            )

        def triple_convolution(first, second, third):
            return convolution(convolution(first, second), third)

        def inverse_majorant(series_absolute, constant_lower):
            inverse = [arb(1) / constant_lower]
            for order in range(1, 3):
                known = sum(
                    (
                        series_absolute[index] * inverse[order - index]
                        for index in range(1, order + 1)
                    ),
                    arb(0),
                )
                inverse.append(known / constant_lower)
            return tuple(inverse)

        error_direct = absolute_upper_series(direct_tail)
        error_first_mass = absolute_upper_series(first_mass_tail)
        error_second_mass = absolute_upper_series(second_mass_tail)
        error_susceptibility = absolute_upper_series(susceptibility_tail)
        projected_first_mass = absolute_upper_series(
            projected_jet.first_high_mass_series
        )
        projected_second_mass = absolute_upper_series(
            projected_jet.second_high_mass_series
        )
        projected_susceptibility = absolute_upper_series(
            projected_jet.mass_susceptibility_series
        )
        projected_lower = arb(
            projected_jet.mass_susceptibility_series[0].lower()
        )
        full_lower = projected_lower - error_susceptibility[0]
        if float(full_lower.lower()) <= 0.0:
            raise RuntimeError(
                "marked susceptibility tail exhausts the projected lower bound"
            )
        projected_inverse = inverse_majorant(
            projected_susceptibility,
            projected_lower,
        )
        full_inverse = inverse_majorant(
            tuple(
                left + right
                for left, right in zip(
                    projected_susceptibility,
                    error_susceptibility,
                )
            ),
            full_lower,
        )
        inverse_difference = triple_convolution(
            projected_inverse,
            error_susceptibility,
            full_inverse,
        )
        correction_tail = tuple(
            first + second + third + fourth
            for first, second, third, fourth in zip(
                triple_convolution(
                    error_first_mass,
                    projected_second_mass,
                    full_inverse,
                ),
                triple_convolution(
                    projected_first_mass,
                    error_second_mass,
                    full_inverse,
                ),
                triple_convolution(
                    error_first_mass,
                    error_second_mass,
                    full_inverse,
                ),
                triple_convolution(
                    projected_first_mass,
                    projected_second_mass,
                    inverse_difference,
                ),
            )
        )
        correction_second = 2 * correction_tail[2]
        total_second = 2 * error_direct[2] + correction_second
        correction_base = correction_tail[0]
        total_base = error_direct[0] + correction_base
        direct_uppers = tuple(
            math.nextafter(float(value.upper()), math.inf)
            for value in error_direct
        )
        first_mass_uppers = tuple(
            math.nextafter(float(value.upper()), math.inf)
            for value in error_first_mass
        )
        second_mass_uppers = tuple(
            math.nextafter(float(value.upper()), math.inf)
            for value in error_second_mass
        )
        susceptibility_uppers = tuple(
            math.nextafter(float(value.upper()), math.inf)
            for value in error_susceptibility
        )
        correction_upper = math.nextafter(
            float(correction_second.upper()),
            math.inf,
        )
        total_upper = math.nextafter(
            float(total_second.upper()),
            math.inf,
        )
        correction_base_upper = math.nextafter(
            float(correction_base.upper()),
            math.inf,
        )
        total_base_upper = math.nextafter(
            float(total_base.upper()),
            math.inf,
        )
        projected_lower_float = math.nextafter(
            float(projected_lower.lower()),
            0.0,
        )
        full_lower_float = math.nextafter(
            float(full_lower.lower()),
            0.0,
        )
    finally:
        ctx.prec = previous

    every_path = bool(
        direct_closed
        and first_mass_closed
        and second_mass_closed
        and susceptibility_closed
    )
    schur_closed = bool(
        projected_jet.closed
        and every_path
        and projected_lower_float > 0.0
        and full_lower_float > 0.0
        and math.isfinite(correction_base_upper)
        and correction_base_upper >= 0.0
        and math.isfinite(total_base_upper)
        and total_base_upper >= correction_base_upper
        and math.isfinite(correction_upper)
        and correction_upper >= 0.0
        and math.isfinite(total_upper)
        and total_upper >= correction_upper
    )
    enclosed = bool(spectral.closed and schur_closed)
    return Chapter6ArbProjectionExteriorTwoHighSecondJet(
        block_count=count,
        finite_block_count=finite,
        tail_block_index=count - 1,
        endpoint_block_index=endpoint_block_index,
        marked_dimension=2 * finite + 1,
        precision_bits=int(precision_bits),
        base_comparison_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        direct_tail_series_uppers=direct_uppers,
        first_high_mass_tail_series_uppers=first_mass_uppers,
        second_high_mass_tail_series_uppers=second_mass_uppers,
        mass_susceptibility_tail_series_uppers=susceptibility_uppers,
        schur_correction_base_response_upper=correction_base_upper,
        fixed_mass_base_response_upper=total_base_upper,
        schur_correction_second_derivative_upper=correction_upper,
        fixed_mass_second_common_derivative_upper=total_upper,
        projected_mass_susceptibility_lower=projected_lower_float,
        full_mass_susceptibility_lower=full_lower_float,
        every_marked_ordered_path_enclosed=every_path,
        schur_tail_algebra_enclosed=schur_closed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_two_high_second_jet_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_two_high_second_jet_open"
        ),
    )


def evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_families: object,
    first_high_block_norm_matrix: object,
    second_high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    projected_jets: object,
    frame: Chapter6SymmetricQuadraticFrame,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorTwoHighQuadraticTensor:
    """Reconstruct the marked fixed-mass two-high quadratic tail."""

    if not isinstance(frame, Chapter6SymmetricQuadraticFrame):
        raise TypeError("frame must be a Chapter6SymmetricQuadraticFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        common_families = tuple(common_taylor_block_norm_families)
        projected = tuple(projected_jets)
    except TypeError as error:
        raise TypeError(
            "common families and projected jets must be sequences"
        ) from error
    if (
        len(common_families) != frame.component_count
        or len(projected) != frame.component_count
    ):
        raise ValueError(
            "common families and projected jets must match the quadratic frame"
        )
    jets = tuple(
        evaluate_chapter6_arb_marked_block_projection_exterior_two_high_second_jet(
            base_comparison_matrix=base_comparison_matrix,
            common_taylor_block_norm_matrices=common,
            first_high_block_norm_matrix=first_high_block_norm_matrix,
            second_high_block_norm_matrix=second_high_block_norm_matrix,
            endpoint_block_index=endpoint_block_index,
            activity_prefactor=activity_prefactor,
            molecular_density=molecular_density,
            projected_jet=projected_jet,
            precision_bits=precision_bits,
        )
        for common, projected_jet in zip(common_families, projected)
    )
    every_jet = bool(
        len(jets) == frame.component_count and all(jet.closed for jet in jets)
    )

    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        homogeneous_uppers = tuple(
            chapter6_enclose_binary64(
                jet.fixed_mass_second_common_derivative_upper
            )
            * arb(sum(entry * entry for entry in direction))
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
            multiplicity = math.factorial(2) // math.prod(
                math.factorial(entry) for entry in alpha
            )
            frobenius_squared += multiplicity * component**2
        frobenius = math.nextafter(
            float(frobenius_squared.sqrt().upper()),
            math.inf,
        )
    finally:
        ctx.prec = previous

    maximum = math.nextafter(
        max(jet.fixed_mass_second_common_derivative_upper for jet in jets),
        math.inf,
    )
    maximum_base = math.nextafter(
        max(jet.fixed_mass_base_response_upper for jet in jets),
        math.inf,
    )
    enclosed = bool(
        every_jet
        and math.isfinite(frobenius)
        and frobenius >= 0.0
        and math.isfinite(maximum_base)
        and maximum_base >= 0.0
        and math.isfinite(maximum)
        and maximum >= 0.0
    )
    return Chapter6ArbProjectionExteriorTwoHighQuadraticTensor(
        direction_count=frame.component_count,
        precision_bits=int(precision_bits),
        directional_jets=jets,
        fixed_slot_quadratic_frobenius_upper=frobenius,
        maximum_base_response_exterior_upper=maximum_base,
        maximum_directional_exterior_upper=maximum,
        every_directional_schur_tail_enclosed=every_jet,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_two_high_quadratic_tensor_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_two_high_quadratic_tensor_open"
        ),
    )


def evaluate_chapter6_arb_marked_block_projection_exterior_one_high_quadratic_tensor(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_families: object,
    high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    frame: Chapter6SymmetricQuadraticFrame,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorOneHighQuadraticTensor:
    """Reconstruct the marked one-high quadratic tensor from magnitude jets."""

    if not isinstance(frame, Chapter6SymmetricQuadraticFrame):
        raise TypeError("frame must be a Chapter6SymmetricQuadraticFrame")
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
            "common_taylor_block_norm_families must match the quadratic frame"
        )
    jets = tuple(
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_second_jet(
            base_comparison_matrix=base_comparison_matrix,
            common_taylor_block_norm_matrices=common,
            high_block_norm_matrix=high_block_norm_matrix,
            endpoint_block_index=endpoint_block_index,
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
            * arb(sum(entry * entry for entry in direction))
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
            multiplicity = math.factorial(2) // math.prod(
                math.factorial(entry) for entry in alpha
            )
            frobenius_squared += multiplicity * component**2
        frobenius = math.nextafter(
            float(frobenius_squared.sqrt().upper()),
            math.inf,
        )
    finally:
        ctx.prec = previous

    embedded = math.nextafter(math.sqrt(3.0) * frobenius, math.inf)
    maximum = math.nextafter(
        max(jet.exterior_response_upper for jet in jets),
        math.inf,
    )
    enclosed = bool(
        every_jet
        and math.isfinite(frobenius)
        and frobenius >= 0.0
        and math.isfinite(embedded)
        and embedded >= math.sqrt(3.0) * frobenius
        and math.isfinite(maximum)
        and maximum >= 0.0
    )
    return Chapter6ArbProjectionExteriorOneHighQuadraticTensor(
        direction_count=frame.component_count,
        precision_bits=int(precision_bits),
        directional_jets=jets,
        fixed_slot_quadratic_frobenius_upper=frobenius,
        embedded_cubic_frobenius_upper=embedded,
        maximum_directional_exterior_upper=maximum,
        every_directional_majorant_enclosed=every_jet,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_one_high_quadratic_tensor_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_one_high_quadratic_tensor_open"
        ),
    )


def evaluate_chapter6_arb_marked_block_projection_exterior_one_high_tensor(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_families: object,
    high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    frame: Chapter6SymmetricCubicFrame,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorOneHighTensor:
    """Reconstruct the marked one-high cubic tensor from magnitude jets."""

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
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet(
            base_comparison_matrix=base_comparison_matrix,
            common_taylor_block_norm_matrices=common,
            high_block_norm_matrix=high_block_norm_matrix,
            endpoint_block_index=endpoint_block_index,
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


def evaluate_chapter6_arb_marked_block_projection_exterior_common_jet(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_matrices: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbMarkedBlockProjectionExteriorCommonJet:
    """Bound the common fourth response from paths visiting the last block.

    The finite shells are retained separately.  A doubled positive comparison
    system marks the first visit to the final (omitted) shell, and a fourth
    order block-Toeplitz exponential plus the exact aggregate resolvent sums
    every chain length before the marked contribution is read out.

    ``common_taylor_block_norm_matrices[k-1]`` contains coefficient, not
    derivative, bounds for order ``k`` of the substituted common generator
    path.
    """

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
            "common_taylor_block_norm_matrices must contain four matrices"
        ) from error
    if len(raw_common) != 4:
        raise ValueError(
            "common_taylor_block_norm_matrices must contain four matrices"
        )
    common = tuple(
        _symmetric_comparison_matrix(
            value,
            f"common_taylor_block_norm_matrices[{index}]",
            diagonal_may_be_negative=False,
        )
        for index, value in enumerate(raw_common)
    )
    if any(matrix.shape != base.shape for matrix in common):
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
        generator_blocks = tuple(
            _marked_multiblock_matrix(matrix, arb_mat)
            for matrix in (base, *common)
        )
        exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            generator_blocks,
            contour_length_ball=arb(1),
            precision_bits=precision_bits,
        )
        transfer = exponential.coefficient_blocks
        resolvent = _arb_resolvent_series(transfer, arb_mat)
        aggregate = _arb_matrix_series_product(
            transfer,
            resolvent,
            arb_mat,
        )
        squared_resolvent = _arb_matrix_series_product(
            resolvent,
            resolvent,
            arb_mat,
        )
        mass = _arb_matrix_series_product(
            transfer,
            squared_resolvent,
            arb_mat,
        )
        output_row = finite + 1 + endpoint_block_index
        output_column = endpoint_block_index
        coefficient = (
            chapter6_enclose_binary64(activity)
            * aggregate[4][output_row, output_column]
            / chapter6_enclose_binary64(density)
        )
        response = math.factorial(4) * coefficient
        upper = math.nextafter(float(abs(response).upper()), math.inf)
        activity_ball = chapter6_enclose_binary64(activity)
        mass_coefficients = tuple(
            activity_ball * matrix[output_row, output_column]
            for matrix in mass
        )
        mass_uppers = tuple(
            math.nextafter(float(abs(value).upper()), math.inf)
            for value in mass_coefficients
        )
        identity = arb_mat(transfer[0].nrows(), transfer[0].ncols())
        for index in range(identity.nrows()):
            identity[index, index] = 1
        second_moment = (
            transfer[0]
            * (identity + transfer[0])
            * resolvent[0]
            * resolvent[0]
            * resolvent[0]
        )
        susceptibility = (
            activity_ball * second_moment[output_row, output_column]
        )
        susceptibility_upper = math.nextafter(
            float(abs(susceptibility).upper()),
            math.inf,
        )
        certificate_entries = tuple(
            matrix[row, column]
            for matrix in (*transfer, *resolvent, *aggregate, *mass, second_moment)
            for row in range(matrix.nrows())
            for column in range(matrix.ncols())
        ) + (*mass_coefficients, susceptibility, response)
        finite_entries = bool(all(entry.is_finite() for entry in certificate_entries))
    finally:
        ctx.prec = previous

    enclosed = bool(
        spectral.closed
        and exponential.closed
        and finite_entries
        and response.is_finite()
        and math.isfinite(upper)
        and upper >= 0.0
    )
    return Chapter6ArbMarkedBlockProjectionExteriorCommonJet(
        order=4,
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
        exterior_mass_coefficient_balls=mass_coefficients,
        exterior_mass_coefficient_uppers=mass_uppers,
        exterior_susceptibility_ball=susceptibility,
        exterior_susceptibility_upper=susceptibility_upper,
        base_comparison_spectrum_enclosed=spectral.closed,
        marked_common_paths_enclosed=enclosed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_marked_block_projection_exterior_common_jet_closed"
            if enclosed
            else "chapter6_arb_marked_block_projection_exterior_common_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_marked_coefficient_perturbation_jet(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_matrices: object,
    perturbation_coefficient_uppers: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbMarkedCoefficientPerturbationJet:
    """Bound a fourth jet difference while preserving the common path.

    The unmarked block evolves under the supplied common comparison path.
    The marked block evolves under the common path plus a scalar identity
    perturbation.  A transition from unmarked to marked inserts the first
    perturbation, so the marked endpoint contains exactly the positive
    comparison of terms with at least one perturbation coefficient.
    """

    base = _symmetric_comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    count = base.shape[0]
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, int)
        or not 0 <= endpoint_block_index < count
    ):
        raise ValueError("endpoint_block_index must select one comparison block")
    try:
        raw_common = tuple(common_taylor_block_norm_matrices)
    except TypeError as error:
        raise TypeError(
            "common_taylor_block_norm_matrices must contain four matrices"
        ) from error
    if len(raw_common) != 4:
        raise ValueError(
            "common_taylor_block_norm_matrices must contain four matrices"
        )
    common = tuple(
        _symmetric_comparison_matrix(
            value,
            f"common_taylor_block_norm_matrices[{index}]",
            diagonal_may_be_negative=False,
        )
        for index, value in enumerate(raw_common)
    )
    if any(matrix.shape != base.shape for matrix in common):
        raise ValueError("every common comparison matrix must match the base")
    try:
        raw_perturbation = tuple(perturbation_coefficient_uppers)
    except TypeError as error:
        raise TypeError(
            "perturbation_coefficient_uppers must contain five values"
        ) from error
    if len(raw_perturbation) != 5:
        raise ValueError(
            "perturbation_coefficient_uppers must contain five values"
        )
    perturbation = tuple(
        _nonnegative_real(
            value,
            f"perturbation_coefficient_uppers[{index}]",
        )
        for index, value in enumerate(raw_perturbation)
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

    spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        base,
        precision_bits=precision_bits,
    )
    common_spectral = spectral.maximum_eigenvalue_upper_bound
    perturbed_spectral = math.nextafter(
        common_spectral + perturbation[0],
        math.inf,
    )
    if perturbed_spectral >= 0.0:
        raise ValueError("the perturbed comparison semigroup must decay")
    gap = math.nextafter(-perturbed_spectral, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        generator_blocks = tuple(
            _marked_coefficient_perturbation_matrix(
                matrix,
                coefficient,
                arb_mat,
            )
            for matrix, coefficient in zip(
                (base, *common),
                perturbation,
            )
        )
        exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            generator_blocks,
            contour_length_ball=arb(1),
            precision_bits=precision_bits,
        )
        transfer = exponential.coefficient_blocks
        resolvent = _arb_resolvent_series(transfer, arb_mat)
        aggregate = _arb_matrix_series_product(
            transfer,
            resolvent,
            arb_mat,
        )
        squared_resolvent = _arb_matrix_series_product(
            resolvent,
            resolvent,
            arb_mat,
        )
        mass = _arb_matrix_series_product(
            transfer,
            squared_resolvent,
            arb_mat,
        )
        output_row = count + endpoint_block_index
        output_column = endpoint_block_index
        activity_ball = chapter6_enclose_binary64(activity)
        density_ball = chapter6_enclose_binary64(density)
        aggregate_difference = tuple(
            activity_ball * matrix[output_row, output_column]
            for matrix in aggregate
        )
        mass_difference = tuple(
            activity_ball * matrix[output_row, output_column]
            for matrix in mass
        )
        aggregate_uppers = tuple(
            math.nextafter(float(abs(value).upper()), math.inf)
            for value in aggregate_difference
        )
        mass_uppers = tuple(
            math.nextafter(float(abs(value).upper()), math.inf)
            for value in mass_difference
        )
        normalized = (
            math.factorial(4)
            * (
                aggregate_difference[4]
                + density_ball
                * chapter6_enclose_binary64(perturbation[4])
            )
            / density_ball
        )
        normalized_upper = math.nextafter(
            float(abs(normalized).upper()),
            math.inf,
        )
        entries = tuple(
            matrix[row, column]
            for matrix in (*transfer, *resolvent, *aggregate, *mass)
            for row in range(matrix.nrows())
            for column in range(matrix.ncols())
        ) + (*aggregate_difference, *mass_difference, normalized)
        finite_entries = bool(all(value.is_finite() for value in entries))
    finally:
        ctx.prec = previous

    enclosed = bool(
        spectral.closed
        and exponential.closed
        and finite_entries
        and math.isfinite(normalized_upper)
        and normalized_upper >= 0.0
    )
    return Chapter6ArbMarkedCoefficientPerturbationJet(
        order=4,
        block_count=count,
        endpoint_block_index=endpoint_block_index,
        marked_dimension=2 * count,
        precision_bits=int(precision_bits),
        common_spectral_upper=common_spectral,
        perturbed_spectral_upper=perturbed_spectral,
        perturbed_spectral_gap_lower=gap,
        perturbation_coefficient_uppers=perturbation,
        aggregate_difference_coefficient_balls=aggregate_difference,
        aggregate_difference_coefficient_uppers=aggregate_uppers,
        mass_difference_coefficient_balls=mass_difference,
        mass_difference_coefficient_uppers=mass_uppers,
        normalized_fixed_mass_difference_ball=normalized,
        normalized_fixed_mass_difference_upper=normalized_upper,
        marked_perturbation_paths_enclosed=enclosed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_marked_coefficient_perturbation_jet_closed"
            if enclosed
            else "chapter6_arb_marked_coefficient_perturbation_jet_open"
        ),
    )


def evaluate_chapter6_arb_marked_block_departure_one_high_jet(
    *,
    base_comparison_matrix: object,
    common_taylor_block_norm_matrices: object,
    high_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbMarkedBlockDepartureJet:
    """Bound paths that start and end in one block but leave it at least once."""

    base = _symmetric_comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    count = base.shape[0]
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, int)
        or not 0 <= endpoint_block_index < count
    ):
        raise ValueError("endpoint_block_index must select one block")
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
    spectral_upper = max(
        spectral.maximum_eigenvalue_upper_bound,
        float(base[endpoint_block_index, endpoint_block_index]),
    )
    if spectral_upper >= 0.0:
        raise ValueError("the marked block comparison semigroup must decay")
    gap = math.nextafter(-spectral_upper, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        blocks = (
            _marked_departure_matrix(
                base,
                endpoint_block_index,
                arb_mat,
            ),
            *(
                _marked_departure_matrix(
                    matrix,
                    endpoint_block_index,
                    arb_mat,
                )
                for matrix in common
            ),
        )
        high_direction = _marked_departure_matrix(
            high,
            endpoint_block_index,
            arb_mat,
        )
        result = evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=high_direction,
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(density),
            spectral_gap_lower=gap,
            precision_bits=precision_bits,
            output_row=1 + endpoint_block_index,
            output_column=0,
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
    return Chapter6ArbMarkedBlockDepartureJet(
        block_count=count,
        endpoint_block_index=endpoint_block_index,
        marked_dimension=count + 1,
        precision_bits=int(precision_bits),
        base_comparison_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        departure_response_ball=response,
        departure_response_upper=upper,
        base_comparison_spectrum_enclosed=spectral.closed,
        every_departure_path_enclosed=enclosed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_marked_block_departure_jet_closed"
            if enclosed
            else "chapter6_arb_marked_block_departure_jet_not_closed"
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


def evaluate_chapter6_arb_quartic_magnitude_frobenius_upper(
    directional_upper_bounds: object,
    *,
    frame: Chapter6SymmetricFourthFrame,
    precision_bits: int = 128,
) -> float:
    """Reconstruct a fourth-tensor Frobenius bound from magnitude data."""

    if not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame must be a Chapter6SymmetricFourthFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        raw_bounds = tuple(directional_upper_bounds)
    except TypeError as error:
        raise TypeError("directional_upper_bounds must be a sequence") from error
    if len(raw_bounds) != frame.component_count:
        raise ValueError(
            "directional_upper_bounds must match the fourth frame"
        )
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
            * arb(sum(entry * entry for entry in direction)) ** 2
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
            multiplicity = math.factorial(4) // math.prod(
                math.factorial(entry) for entry in alpha
            )
            squared += multiplicity * component**2
        upper = math.nextafter(float(squared.sqrt().upper()), math.inf)
    finally:
        ctx.prec = previous
    if not math.isfinite(upper) or upper < 0.0:
        raise RuntimeError("quartic magnitude reconstruction did not close")
    return upper

@dataclass(frozen=True)
class Chapter6ArbBivariateMarkedTailAggregateMassJet:
    """P10-count resolved all-length bounds for paths visiting the tail."""

    maximum_total_order: int
    block_count: int
    endpoint_block_index: int
    marked_dimension: int
    precision_bits: int
    monomials: tuple[tuple[int, int], ...]
    aggregate_coefficient_balls: tuple[Any, ...]
    mass_coefficient_balls: tuple[Any, ...]
    aggregate_coefficient_upper_bounds: tuple[float, ...]
    mass_coefficient_upper_bounds: tuple[float, ...]
    base_comparison_spectral_upper: float
    marked_majorant_gap_lower: float
    base_comparison_spectrum_enclosed: bool
    every_marked_tail_path_enclosed: bool
    infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    def _coefficient_upper(
        self,
        values: tuple[float, ...],
        first_order: int,
        second_order: int,
    ) -> float:
        monomial = (int(first_order), int(second_order))
        try:
            index = self.monomials.index(monomial)
        except ValueError as error:
            raise ValueError(
                "the requested monomial is outside the retained triangle"
            ) from error
        return values[index]

    def aggregate_coefficient_upper(
        self,
        first_order: int,
        second_order: int,
    ) -> float:
        return self._coefficient_upper(
            self.aggregate_coefficient_upper_bounds,
            first_order,
            second_order,
        )

    def mass_coefficient_upper(
        self,
        first_order: int,
        second_order: int,
    ) -> float:
        return self._coefficient_upper(
            self.mass_coefficient_upper_bounds,
            first_order,
            second_order,
        )

    @property
    def closed(self) -> bool:
        expected = (
            (self.maximum_total_order + 1)
            * (self.maximum_total_order + 2)
            // 2
        )
        return bool(
            1 <= self.maximum_total_order <= 4
            and self.block_count >= 2
            and 0 <= self.endpoint_block_index < self.block_count - 1
            and self.marked_dimension == 2 * self.block_count - 1
            and len(self.monomials) == expected
            and len(self.aggregate_coefficient_balls) == expected
            and len(self.mass_coefficient_balls) == expected
            and len(self.aggregate_coefficient_upper_bounds) == expected
            and len(self.mass_coefficient_upper_bounds) == expected
            and self.base_comparison_spectral_upper < 0.0
            and self.marked_majorant_gap_lower > 0.0
            and self.base_comparison_spectrum_enclosed
            and self.every_marked_tail_path_enclosed
            and self.infinite_length_sum_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_bivariate_marked_tail_aggregate_mass_jet_closed"
        )


def evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet(
    *,
    base_comparison_matrix: object,
    first_direction_block_norm_matrix: object,
    second_direction_block_norm_matrix: object,
    multiplier_coefficient_absolute_uppers: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    precision_bits: int = 128,
) -> Chapter6ArbBivariateMarkedTailAggregateMassJet:
    """Resolve marked-tail coefficients by two direction-slot counts.

    The fixed-mass multiplier is majorized by
    ``sum_j m_j (|t| + |u|)^j``. Its ``(a,b)`` coefficient is therefore
    ``binomial(a+b,a) m_(a+b)``. The bivariate block lift preserves these
    coefficients separately instead of combining P10 and P12+ before the
    nonlinear all-length response is evaluated.
    """

    base = _symmetric_comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    first = _symmetric_comparison_matrix(
        first_direction_block_norm_matrix,
        "first_direction_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    second = _symmetric_comparison_matrix(
        second_direction_block_norm_matrix,
        "second_direction_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    if first.shape != base.shape or second.shape != base.shape:
        raise ValueError("base and direction block matrices must have one shape")
    base = np.nextafter(base, math.inf)
    first = np.nextafter(first, math.inf)
    second = np.nextafter(second, math.inf)
    count = base.shape[0]
    finite = count - 1
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, int)
        or not 0 <= endpoint_block_index < finite
    ):
        raise ValueError("endpoint_block_index must select a finite block")
    if isinstance(multiplier_coefficient_absolute_uppers, (str, bytes)):
        raise TypeError(
            "multiplier_coefficient_absolute_uppers must be a sequence"
        )
    try:
        raw_multiplier = tuple(multiplier_coefficient_absolute_uppers)
    except TypeError as error:
        raise TypeError(
            "multiplier_coefficient_absolute_uppers must be a sequence"
        ) from error
    if not 1 <= len(raw_multiplier) <= 4:
        raise ValueError(
            "multiplier_coefficient_absolute_uppers must contain "
            "orders one through four"
        )
    multiplier = tuple(
        math.nextafter(
            _nonnegative_real(
                value,
                f"multiplier_coefficient_absolute_uppers[{index}]",
            ),
            math.inf,
        )
        for index, value in enumerate(raw_multiplier)
    )
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    if activity <= 0.0:
        raise ValueError("activity_prefactor must be positive")
    activity = math.nextafter(activity, math.inf)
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
    spectral_upper = max(
        spectral.maximum_eigenvalue_upper_bound,
        float(base[endpoint_block_index, endpoint_block_index]),
    )
    if spectral_upper >= 0.0:
        raise ValueError("the bivariate marked-tail comparison must decay")
    gap = math.nextafter(-spectral_upper, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        marked_size = 2 * count - 1
        identity = _arb_identity_matrix(marked_size, arb, arb_mat)
        coefficient_blocks = {
            (0, 0): _marked_multiblock_matrix(base, arb_mat),
            (1, 0): (
                _marked_multiblock_matrix(first, arb_mat)
                + identity * chapter6_enclose_binary64(multiplier[0])
            ),
            (0, 1): (
                _marked_multiblock_matrix(second, arb_mat)
                + identity * chapter6_enclose_binary64(multiplier[0])
            ),
        }
        for total_order in range(2, len(multiplier) + 1):
            scalar = multiplier[total_order - 1]
            for first_order in range(total_order + 1):
                coefficient_blocks[
                    (first_order, total_order - first_order)
                ] = identity * chapter6_enclose_binary64(
                    math.comb(total_order, first_order) * scalar
                )

        moments = evaluate_chapter6_arb_bivariate_length_moment_jet(
            generator_coefficient_blocks=coefficient_blocks,
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_total_order=len(multiplier),
            maximum_length_moment=5,
            output_row=count + endpoint_block_index,
            output_column=endpoint_block_index,
            precision_bits=precision_bits,
        )
        aggregate_balls = moments.length_moment_coefficient_balls[0]
        mass_balls = moments.length_moment_coefficient_balls[1]

        def outward_upper(value: Any) -> float:
            upper = float(abs(value).upper())
            allowance = (
                4096.0
                * np.finfo(float).eps
                * max(1.0, upper)
                * moments.lifted_dimension
            )
            return math.nextafter(upper + allowance, math.inf)

        aggregate_uppers = tuple(
            outward_upper(value) for value in aggregate_balls
        )
        mass_uppers = tuple(outward_upper(value) for value in mass_balls)
        entries_finite = bool(
            moments.closed
            and all(value.is_finite() for value in aggregate_balls)
            and all(value.is_finite() for value in mass_balls)
        )
    finally:
        ctx.prec = previous

    infinite = bool(entries_finite and spectral_upper < 0.0)
    enclosed = bool(
        spectral.closed
        and entries_finite
        and infinite
        and all(
            math.isfinite(value) and value >= 0.0
            for value in (*aggregate_uppers, *mass_uppers)
        )
    )
    return Chapter6ArbBivariateMarkedTailAggregateMassJet(
        maximum_total_order=len(multiplier),
        block_count=count,
        endpoint_block_index=endpoint_block_index,
        marked_dimension=2 * count - 1,
        precision_bits=int(precision_bits),
        monomials=moments.monomials,
        aggregate_coefficient_balls=aggregate_balls,
        mass_coefficient_balls=mass_balls,
        aggregate_coefficient_upper_bounds=aggregate_uppers,
        mass_coefficient_upper_bounds=mass_uppers,
        base_comparison_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        base_comparison_spectrum_enclosed=spectral.closed,
        every_marked_tail_path_enclosed=enclosed,
        infinite_length_sum_certified=infinite,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_bivariate_marked_tail_aggregate_mass_jet_closed"
            if enclosed
            else "chapter6_arb_bivariate_marked_tail_aggregate_mass_jet_open"
        ),
    )
