"""Fail-closed angular Galerkin transport bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_rectangular_frobenius_upper,
)


@dataclass(frozen=True)
class Chapter6WLCL60L200SourceIdentity:
    """Identity of the projected source used by the L60 and L200 generators."""

    low_maximum_degree: int
    high_maximum_degree: int
    low_molecular_density: float
    high_molecular_density: float
    low_lambda_effective: float
    high_lambda_effective: float
    low_field_coefficients: np.ndarray
    high_field_coefficients: np.ndarray
    density_absolute_difference: float
    lambda_absolute_difference: float
    low_field_max_absolute_difference: float
    high_field_tail_l2_norm: float
    same_projected_source: bool
    zero_high_field_tail: bool
    angular_galerkin_transport_only: bool
    nonzero_high_base_transport: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.low_maximum_degree == 60
            and self.high_maximum_degree == 200
            and self.density_absolute_difference == 0.0
            and self.lambda_absolute_difference == 0.0
            and self.low_field_max_absolute_difference == 0.0
            and self.high_field_tail_l2_norm == 0.0
            and self.same_projected_source
            and self.zero_high_field_tail
            and self.angular_galerkin_transport_only
            and not self.nonzero_high_base_transport
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_wlc_l60_l200_source_identity_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCLowDirectionBlockEnvelope:
    """Uniform P2468 direction bound on the three angular blocks."""

    direction_count: int
    block_count: int
    angular_dimension: int
    direction_degrees: tuple[int, ...]
    interaction_weights: tuple[float, ...]
    block_operator_norm_upper: np.ndarray
    direction_supremum_upper: float
    every_block_norm_enclosed: bool
    cauchy_frobenius_enclosed: bool
    harmonic_support_exhausted: bool
    finite_angular_envelope_certified: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_count == 4
            and self.block_count == 3
            and self.angular_dimension > 0
            and self.block_operator_norm_upper.shape == (3, 3)
            and np.array_equal(
                self.block_operator_norm_upper,
                self.block_operator_norm_upper.T,
            )
            and np.all(np.isfinite(self.block_operator_norm_upper))
            and np.all(self.block_operator_norm_upper >= 0.0)
            and self.direction_supremum_upper > 0.0
            and self.every_block_norm_enclosed
            and self.cauchy_frobenius_enclosed
            and self.harmonic_support_exhausted
            and self.finite_angular_envelope_certified
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_wlc_low_direction_block_envelope_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCLowTensorTransportAssessment:
    """Fail-closed assessment of localized and ballwise L200 transport."""

    source_identity: Chapter6WLCL60L200SourceIdentity
    localized_uniform_low_response_bound: float
    maximum_permitted_low_response_bound: float
    localized_schur_correction_bound: float
    working_energy_radius: float
    generic_marked_c2_upper: float
    symmetric_ball_first_failed_gate: str
    localized_box_enclosed: bool
    preselected_box_response_certified: bool
    conditional_scalar_schur_budget_verified: bool
    componentwise_correction_localized: bool
    localized_transport_certified: bool
    generic_marked_budget_verified: bool
    symmetric_ball_enclosed: bool
    finite_angular_transport_certified: bool
    uniform_l200_low_block: bool
    nonzero_high_base_transport: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def audited(self) -> bool:
        expected_preselected = bool(
            self.source_identity.closed
            and self.localized_box_enclosed
            and self.localized_uniform_low_response_bound
            < self.maximum_permitted_low_response_bound
        )
        expected_conditional_schur = bool(
            expected_preselected
            and self.localized_schur_correction_bound
            < self.working_energy_radius
        )
        expected_local_transport = bool(
            expected_conditional_schur
            and self.componentwise_correction_localized
        )
        expected_generic = bool(
            self.generic_marked_c2_upper
            < self.maximum_permitted_low_response_bound
        )
        expected_global = bool(
            expected_local_transport and self.symmetric_ball_enclosed
        )
        expected_status = (
            "uniform_l200_transport_certified"
            if expected_global
            else (
                "preselected_box_conditional_schur_only"
                if expected_conditional_schur
                else "transport_open"
            )
        )
        failure_semantics = bool(
            (
                self.symmetric_ball_enclosed
                and self.symmetric_ball_first_failed_gate == ""
            )
            or (
                not self.symmetric_ball_enclosed
                and self.symmetric_ball_first_failed_gate != ""
            )
        )
        return bool(
            expected_preselected
            == self.preselected_box_response_certified
            and expected_conditional_schur
            == self.conditional_scalar_schur_budget_verified
            and expected_local_transport
            == self.localized_transport_certified
            and expected_generic == self.generic_marked_budget_verified
            and expected_global
            == self.finite_angular_transport_certified
            == self.uniform_l200_low_block
            and failure_semantics
            and not self.nonzero_high_base_transport
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status == expected_status
        )


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be an even integer")
    return degree


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _decimal_sqrt_upper(terms: tuple[Decimal, ...]) -> float:
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        value = sum(terms, Decimal(0)).sqrt()
    candidate = float(value)
    if not math.isfinite(candidate):
        raise ValueError("outward square-root bound must be finite")
    return math.nextafter(candidate, math.inf)


def _field_coefficients(
    values: object,
    *,
    maximum_degree: int,
    name: str,
) -> np.ndarray:
    coefficients = np.asarray(values, dtype=float)
    if coefficients.shape != (maximum_degree // 2,):
        raise ValueError(
            f"{name} must have shape ({maximum_degree // 2},)"
        )
    if np.any(~np.isfinite(coefficients)):
        raise ValueError(f"{name} must contain only finite values")
    result = coefficients.copy()
    result.setflags(write=False)
    return result


def _validated_block_slices(
    values: object,
    *,
    dimension: int,
) -> tuple[slice, slice, slice]:
    try:
        blocks = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("block_slices must contain three slices") from error
    if len(blocks) != 3 or any(not isinstance(value, slice) for value in blocks):
        raise ValueError("block_slices must contain three slices")
    normalized = []
    expected_start = 0
    for value in blocks:
        if value.step not in (None, 1):
            raise ValueError("block_slices must be contiguous")
        start = 0 if value.start is None else int(value.start)
        stop = dimension if value.stop is None else int(value.stop)
        if start != expected_start or stop <= start or stop > dimension:
            raise ValueError("block_slices must be contiguous")
        normalized.append(slice(start, stop))
        expected_start = stop
    if expected_start != dimension:
        raise ValueError("block_slices must be contiguous and exhaustive")
    return tuple(normalized)  # type: ignore[return-value]


def evaluate_chapter6_wlc_low_direction_block_envelope(
    *,
    gaunt_matrices: object,
    interaction_weights: object,
    direction_degrees: object,
    basis_degrees: object,
    block_slices: object,
    precision_bits: int = 128,
) -> Chapter6WLCLowDirectionBlockEnvelope:
    """Bound every unit P2468 direction on a three-block angular split."""

    try:
        raw_matrices = tuple(gaunt_matrices)  # type: ignore[arg-type]
        raw_weights = tuple(interaction_weights)  # type: ignore[arg-type]
        raw_degrees = tuple(direction_degrees)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "gaunt_matrices, interaction_weights, and direction_degrees "
            "must be sequences"
        ) from error
    if not len(raw_matrices) == len(raw_weights) == len(raw_degrees) == 4:
        raise ValueError("the low direction envelope requires P2, P4, P6, P8")
    matrices = tuple(np.asarray(value, dtype=float) for value in raw_matrices)
    if (
        not matrices
        or any(
            matrix.ndim != 2
            or matrix.shape != matrices[0].shape
            or matrix.shape[0] != matrix.shape[1]
            or np.any(~np.isfinite(matrix))
            for matrix in matrices
        )
    ):
        raise ValueError("gaunt_matrices must be finite equal square matrices")
    dimension = matrices[0].shape[0]
    weights = tuple(
        _positive_real(value, f"interaction_weights[{index}]")
        for index, value in enumerate(raw_weights)
    )
    degrees = tuple(
        _even_degree(value, f"direction_degrees[{index}]")
        for index, value in enumerate(raw_degrees)
    )
    if degrees != (2, 4, 6, 8):
        raise ValueError("direction_degrees must equal (2, 4, 6, 8)")
    basis = np.asarray(basis_degrees)
    if (
        basis.shape != (dimension,)
        or np.any(basis != np.arange(0, 2 * dimension, 2))
    ):
        raise ValueError("basis_degrees must be consecutive nonnegative evens")
    blocks = _validated_block_slices(block_slices, dimension=dimension)

    supremum = _decimal_sqrt_upper(
        tuple(
            Decimal.from_float(weight) * Decimal(2 * degree + 1)
            for weight, degree in zip(weights, degrees)
        )
    )
    envelope = np.zeros((3, 3), dtype=float)
    every_block = True
    for row in range(3):
        for column in range(row, 3):
            if row == column == 2:
                upper = supremum
            elif row == 0 and column == 2:
                upper = 0.0
            else:
                component_uppers = []
                for matrix in matrices:
                    certificate = (
                        evaluate_chapter6_arb_rectangular_frobenius_upper(
                            matrix[blocks[row], blocks[column]],
                            precision_bits=precision_bits,
                        )
                    )
                    component_uppers.append(
                        certificate.frobenius_norm_upper
                    )
                    every_block = bool(every_block and certificate.closed)
                upper = _decimal_sqrt_upper(
                    tuple(
                        Decimal.from_float(weight)
                        * Decimal.from_float(component_upper) ** 2
                        for weight, component_upper in zip(
                            weights,
                            component_uppers,
                        )
                    )
                )
                upper = min(upper, supremum)
            envelope[row, column] = envelope[column, row] = upper

    low_maximum = int(basis[blocks[0]][-1])
    tail_minimum = int(basis[blocks[2]][0])
    separated_by_degree = bool(
        tail_minimum > low_maximum + max(degrees)
    )
    explicit_zero = bool(
        all(
            np.count_nonzero(matrix[blocks[0], blocks[2]]) == 0
            for matrix in matrices
        )
    )
    support = bool(separated_by_degree or explicit_zero)
    enclosed = bool(
        every_block
        and support
        and np.all(np.isfinite(envelope))
        and np.all(envelope >= 0.0)
        and envelope[0, 2] == envelope[2, 0] == 0.0
    )
    readonly_envelope = envelope.copy()
    readonly_envelope.setflags(write=False)
    return Chapter6WLCLowDirectionBlockEnvelope(
        direction_count=len(matrices),
        block_count=len(blocks),
        angular_dimension=dimension,
        direction_degrees=degrees,
        interaction_weights=weights,
        block_operator_norm_upper=readonly_envelope,
        direction_supremum_upper=supremum,
        every_block_norm_enclosed=every_block,
        cauchy_frobenius_enclosed=enclosed,
        harmonic_support_exhausted=support,
        finite_angular_envelope_certified=enclosed,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_wlc_low_direction_block_envelope_closed"
            if enclosed
            else "chapter6_wlc_low_direction_block_envelope_open"
        ),
    )


def evaluate_chapter6_wlc_low_tensor_transport_assessment(
    *,
    source_identity: Chapter6WLCL60L200SourceIdentity,
    localized_uniform_low_response_bound: float,
    maximum_permitted_low_response_bound: float,
    localized_schur_correction_bound: float,
    working_energy_radius: float,
    generic_marked_c2_upper: float,
    localized_box_enclosed: bool,
    symmetric_ball_enclosed: bool,
    symmetric_ball_first_failed_gate: str,
) -> Chapter6WLCLowTensorTransportAssessment:
    """Classify a local L200 enclosure without promoting a failed ball gate."""

    if not isinstance(source_identity, Chapter6WLCL60L200SourceIdentity):
        raise TypeError(
            "source_identity must be a Chapter6WLCL60L200SourceIdentity"
        )
    localized = _positive_real(
        localized_uniform_low_response_bound,
        "localized_uniform_low_response_bound",
    )
    maximum = _positive_real(
        maximum_permitted_low_response_bound,
        "maximum_permitted_low_response_bound",
    )
    correction = _positive_real(
        localized_schur_correction_bound,
        "localized_schur_correction_bound",
    )
    radius = _positive_real(working_energy_radius, "working_energy_radius")
    marked = _nonnegative_real(
        generic_marked_c2_upper,
        "generic_marked_c2_upper",
    )
    if not isinstance(localized_box_enclosed, bool):
        raise TypeError("localized_box_enclosed must be boolean")
    if not isinstance(symmetric_ball_enclosed, bool):
        raise TypeError("symmetric_ball_enclosed must be boolean")
    if not isinstance(symmetric_ball_first_failed_gate, str):
        raise TypeError("symmetric_ball_first_failed_gate must be a string")
    failed_gate = symmetric_ball_first_failed_gate.strip()
    if symmetric_ball_enclosed == bool(failed_gate):
        raise ValueError(
            "symmetric_ball_first_failed_gate must be present exactly "
            "when the symmetric ball is open"
        )

    preselected_response = bool(
        source_identity.closed
        and localized_box_enclosed
        and localized < maximum
    )
    conditional_schur = bool(preselected_response and correction < radius)
    componentwise_localized = False
    local_transport = bool(conditional_schur and componentwise_localized)
    generic = bool(marked < maximum)
    global_transport = bool(local_transport and symmetric_ball_enclosed)
    return Chapter6WLCLowTensorTransportAssessment(
        source_identity=source_identity,
        localized_uniform_low_response_bound=localized,
        maximum_permitted_low_response_bound=maximum,
        localized_schur_correction_bound=correction,
        working_energy_radius=radius,
        generic_marked_c2_upper=marked,
        symmetric_ball_first_failed_gate=failed_gate,
        localized_box_enclosed=localized_box_enclosed,
        preselected_box_response_certified=preselected_response,
        conditional_scalar_schur_budget_verified=conditional_schur,
        componentwise_correction_localized=componentwise_localized,
        localized_transport_certified=local_transport,
        generic_marked_budget_verified=generic,
        symmetric_ball_enclosed=symmetric_ball_enclosed,
        finite_angular_transport_certified=global_transport,
        uniform_l200_low_block=global_transport,
        nonzero_high_base_transport=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "uniform_l200_transport_certified"
            if global_transport
            else (
                "preselected_box_conditional_schur_only"
                if conditional_schur
                else "transport_open"
            )
        ),
    )


def evaluate_chapter6_wlc_l60_l200_source_identity(
    *,
    low_maximum_degree: int,
    high_maximum_degree: int,
    low_molecular_density: float,
    high_molecular_density: float,
    low_lambda_effective: float,
    high_lambda_effective: float,
    low_field_coefficients: object,
    high_field_coefficients: object,
) -> Chapter6WLCL60L200SourceIdentity:
    """Verify that the two Galerkin generators use exactly one P60 source."""

    low_degree = _even_degree(
        low_maximum_degree,
        "low_maximum_degree",
    )
    high_degree = _even_degree(
        high_maximum_degree,
        "high_maximum_degree",
    )
    if low_degree != 60 or high_degree != 200:
        raise ValueError(
            "the current source identity requires L60 and L200"
        )
    low_density = _finite_real(
        low_molecular_density,
        "low_molecular_density",
    )
    high_density = _finite_real(
        high_molecular_density,
        "high_molecular_density",
    )
    low_lambda = _finite_real(
        low_lambda_effective,
        "low_lambda_effective",
    )
    high_lambda = _finite_real(
        high_lambda_effective,
        "high_lambda_effective",
    )
    low_field = _field_coefficients(
        low_field_coefficients,
        maximum_degree=low_degree,
        name="low_field_coefficients",
    )
    high_field = _field_coefficients(
        high_field_coefficients,
        maximum_degree=high_degree,
        name="high_field_coefficients",
    )

    projected_high = high_field[: low_degree // 2]
    high_tail = high_field[low_degree // 2 :]
    density_difference = float(abs(high_density - low_density))
    lambda_difference = float(abs(high_lambda - low_lambda))
    low_field_difference = float(
        np.max(np.abs(projected_high - low_field), initial=0.0)
    )
    high_tail_norm = float(np.linalg.norm(high_tail))
    same_source = bool(
        density_difference == 0.0
        and lambda_difference == 0.0
        and np.array_equal(projected_high, low_field)
    )
    zero_tail = bool(np.count_nonzero(high_tail) == 0)
    transport_only = bool(same_source and zero_tail)
    return Chapter6WLCL60L200SourceIdentity(
        low_maximum_degree=low_degree,
        high_maximum_degree=high_degree,
        low_molecular_density=low_density,
        high_molecular_density=high_density,
        low_lambda_effective=low_lambda,
        high_lambda_effective=high_lambda,
        low_field_coefficients=low_field,
        high_field_coefficients=high_field,
        density_absolute_difference=density_difference,
        lambda_absolute_difference=lambda_difference,
        low_field_max_absolute_difference=low_field_difference,
        high_field_tail_l2_norm=high_tail_norm,
        same_projected_source=same_source,
        zero_high_field_tail=zero_tail,
        angular_galerkin_transport_only=transport_only,
        nonzero_high_base_transport=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_wlc_l60_l200_source_identity_closed"
            if transport_only
            else "chapter6_wlc_l60_l200_source_identity_open"
        ),
    )
