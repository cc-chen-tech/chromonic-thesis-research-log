"""Correlated all-length one-high response identities for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    _validated_arb_coefficient_blocks,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet_balls,
)
from chromonic.chapter6_wlc_arb_sparse_ordered_exp import (
    evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    Chapter6ArbSymmetricCubicTensorND,
    Chapter6SymmetricCubicFrame,
    chapter6_p2468_anchored_cubic_frame,
    evaluate_chapter6_arb_symmetric_cubic_tensor_nd,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    Chapter6ArbSymmetricQuadraticTensorND,
    Chapter6SymmetricQuadraticFrame,
    chapter6_p2468_anchored_quadratic_frame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
)


@dataclass(frozen=True)
class Chapter6WLCOneHighAllLengthResponse:
    """Exact derivative of the all-length aggregate resolvent."""

    dimension: int
    activity_prefactor: float
    molecular_density: float
    transfer_spectral_radius_upper: float
    aggregate_resolvent_norm: float
    normalized_one_high_response: float
    all_length_resolvent_identity_closed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.all_length_resolvent_identity_closed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_one_high_all_length_response_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCOneHighEnvelopeThirdResponse:
    """Third common derivative after one envelope-theorem derivative."""

    multiplier_derivatives: tuple[float, float, float]
    signed_contributions: tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ]
    response: float
    high_multiplier_derivatives_required: int
    one_high_envelope_identity_closed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_multiplier_derivatives_required == 0
            and self.one_high_envelope_identity_closed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_one_high_envelope_third_response_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedOneHighJet:
    """Arb enclosure of one high and three common fixed-mass derivatives."""

    order: int
    block_size: int
    precision_bits: int
    spectral_gap_lower: float
    transfer_spectral_radius_upper_bound: float
    normalized_one_high_third_derivative_ball: Any
    maximum_output_radius: float
    high_multiplier_derivatives_required: int
    doubled_exponential_jet_enclosed: bool
    aggregate_resolvent_series_enclosed: bool
    infinite_length_sum_certified: bool
    correlated_one_high_jet_enclosed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 3
            and self.high_multiplier_derivatives_required == 0
            and self.doubled_exponential_jet_enclosed
            and self.aggregate_resolvent_series_enclosed
            and self.infinite_length_sum_certified
            and self.correlated_one_high_jet_enclosed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_correlated_one_high_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedOneHighSecondJet:
    """Arb enclosure of one high and two common fixed-mass derivatives."""

    order: int
    block_size: int
    precision_bits: int
    spectral_gap_lower: float
    transfer_spectral_radius_upper_bound: float
    normalized_one_high_second_derivative_ball: Any
    maximum_output_radius: float
    high_multiplier_derivatives_required: int
    doubled_exponential_jet_enclosed: bool
    aggregate_resolvent_series_enclosed: bool
    infinite_length_sum_certified: bool
    correlated_one_high_jet_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 2
            and self.high_multiplier_derivatives_required == 0
            and self.doubled_exponential_jet_enclosed
            and self.aggregate_resolvent_series_enclosed
            and self.infinite_length_sum_certified
            and self.correlated_one_high_jet_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_correlated_one_high_second_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedOneHighTensor:
    """Arb one-high trilinear tensor over a common low-mode frame."""

    direction_count: int
    precision_bits: int
    spectral_gap_lower: float
    directional_jets: tuple[Chapter6ArbCorrelatedOneHighJet, ...]
    tensor: Chapter6ArbSymmetricCubicTensorND
    embedded_fourth_frobenius_upper: float
    maximum_directional_response_upper: float
    every_directional_jet_enclosed: bool
    one_high_correlated_tensor_enclosed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.one_high_correlated_tensor_enclosed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_correlated_one_high_tensor_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedOneHighQuadraticTensor:
    """Arb one-high quadratic tensor over a common low-mode frame."""

    direction_count: int
    precision_bits: int
    spectral_gap_lower: float
    directional_jets: tuple[Chapter6ArbCorrelatedOneHighSecondJet, ...]
    tensor: Chapter6ArbSymmetricQuadraticTensorND
    embedded_cubic_frobenius_upper: float
    maximum_directional_response_upper: float
    every_directional_jet_enclosed: bool
    one_high_correlated_tensor_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.one_high_correlated_tensor_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_correlated_one_high_quadratic_tensor_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedTwoHighSecondJet:
    """Two high insertions and two common derivatives at fixed mass."""

    order: int
    block_size: int
    precision_bits: int
    spectral_gap_lower: float
    direct_two_high_series: tuple[Any, Any, Any]
    first_high_mass_series: tuple[Any, Any, Any]
    second_high_mass_series: tuple[Any, Any, Any]
    mass_susceptibility_series: tuple[Any, Any, Any]
    fixed_mass_two_high_series: tuple[Any, Any, Any]
    mass_susceptibility_ball: Any
    fixed_mass_second_common_derivative_ball: Any
    maximum_output_radius: float
    certified_mass_susceptibility_used: bool
    certified_mass_susceptibility_overlap: bool
    ordered_two_insertion_paths_enclosed: bool
    aggregate_resolvent_series_enclosed: bool
    fixed_mass_schur_complement_enclosed: bool
    infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 2
            and (
                not self.certified_mass_susceptibility_used
                or self.certified_mass_susceptibility_overlap
            )
            and self.ordered_two_insertion_paths_enclosed
            and self.aggregate_resolvent_series_enclosed
            and self.fixed_mass_schur_complement_enclosed
            and self.infinite_length_sum_certified
            and float(self.mass_susceptibility_ball.lower()) > 0.0
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_correlated_two_high_second_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedTwoHighQuadraticTensor:
    """Fixed-slot ``T(h,k,.,.)`` tensor over the P2468 low frame."""

    direction_count: int
    precision_bits: int
    spectral_gap_lower: float
    directional_jets: tuple[Chapter6ArbCorrelatedTwoHighSecondJet, ...]
    tensor: Chapter6ArbSymmetricQuadraticTensorND
    fixed_slot_low_pair_frobenius_upper: float
    uniform_fixed_mass_base_response_upper: float
    maximum_directional_response_upper: float
    every_directional_jet_enclosed: bool
    every_base_response_enclosed: bool
    two_high_quadratic_tensor_enclosed: bool
    full_p2468_ball_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_count == 10
            and self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.two_high_quadratic_tensor_enclosed
            and self.fixed_slot_low_pair_frobenius_upper
            == self.tensor.frobenius_norm_upper_bound
            and self.uniform_fixed_mass_base_response_upper >= 0.0
            and self.every_base_response_enclosed
            and not self.full_p2468_ball_enclosed
            and not self.uniform_all_degree_c2_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_correlated_two_high_quadratic_tensor_enclosed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _symmetric_matrix(value: object, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError(f"{name} must be a finite nonempty square matrix")
    scale = max(1.0, float(np.linalg.norm(matrix, ord=2)))
    defect = float(np.linalg.norm(matrix - matrix.T, ord=2))
    if defect > 64.0 * np.finfo(float).eps * scale:
        raise ValueError(f"{name} must be symmetric")
    return np.asarray(0.5 * (matrix + matrix.T), dtype=float)


def evaluate_chapter6_one_high_all_length_response(
    *,
    one_step_transfer: object,
    one_step_high_derivative: object,
    activity_prefactor: float,
    molecular_density: float,
) -> Chapter6WLCOneHighAllLengthResponse:
    """Evaluate the exact all-length one-high aggregate derivative.

    If ``B=exp(G-lambda I)`` and ``R=(I-B)^(-1)``, then

    ``sum_(n>=1) B^n = B R = R-I``.

    Differentiating the latter identity gives

    ``D_h sum_(n>=1) B^n = R (D_h B) R``.

    This sums every annealed chain length before taking absolute values.
    """

    transfer = _symmetric_matrix(one_step_transfer, "one_step_transfer")
    high = _symmetric_matrix(
        one_step_high_derivative,
        "one_step_high_derivative",
    )
    if high.shape != transfer.shape:
        raise ValueError(
            "one_step_high_derivative must match one_step_transfer"
        )
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    spectral_radius = float(
        np.max(np.abs(np.linalg.eigvalsh(transfer)))
    )
    if spectral_radius >= 1.0:
        raise ValueError(
            "one_step_transfer spectral radius must be below one"
        )
    identity = np.eye(len(transfer))
    resolvent = np.linalg.inv(identity - transfer)
    axis = np.zeros(len(transfer))
    axis[0] = 1.0
    response = float(
        activity * axis @ resolvent @ high @ resolvent @ axis / density
    )
    resolvent_norm = float(np.linalg.norm(resolvent, ord=2))
    finite = bool(
        math.isfinite(spectral_radius)
        and 0.0 <= spectral_radius < 1.0
        and math.isfinite(resolvent_norm)
        and resolvent_norm > 0.0
        and math.isfinite(response)
    )
    return Chapter6WLCOneHighAllLengthResponse(
        dimension=len(transfer),
        activity_prefactor=activity,
        molecular_density=density,
        transfer_spectral_radius_upper=spectral_radius,
        aggregate_resolvent_norm=resolvent_norm,
        normalized_one_high_response=response,
        all_length_resolvent_identity_closed=finite,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_one_high_all_length_response_closed"
            if finite
            else "chapter6_wlc_one_high_all_length_response_not_closed"
        ),
    )


def chapter6_one_high_envelope_third_response(
    *,
    h_fff: float,
    h_ff_lambda: float,
    h_f_lambda2: float,
    h_lambda3: float,
    h_f_lambda: float,
    h_lambda2: float,
    h_lambda: float,
    multiplier_f: float,
    multiplier_ff: float,
    multiplier_fff: float,
) -> Chapter6WLCOneHighEnvelopeThirdResponse:
    """Apply the exact fixed-mass envelope identity.

    For ``F(f)=A(f,lambda(f))+rho lambda(f)`` with
    ``A_lambda=-rho``, the first high derivative is simply ``A_h``.
    Three subsequent common derivatives therefore use only the pure-common
    multiplier derivatives.  No derivative of ``lambda`` containing the high
    direction occurs.
    """

    partials = tuple(
        _finite_real(value, name)
        for value, name in (
            (h_fff, "h_fff"),
            (h_ff_lambda, "h_ff_lambda"),
            (h_f_lambda2, "h_f_lambda2"),
            (h_lambda3, "h_lambda3"),
            (h_f_lambda, "h_f_lambda"),
            (h_lambda2, "h_lambda2"),
            (h_lambda, "h_lambda"),
        )
    )
    multiplier = tuple(
        _finite_real(value, name)
        for value, name in (
            (multiplier_f, "multiplier_f"),
            (multiplier_ff, "multiplier_ff"),
            (multiplier_fff, "multiplier_fff"),
        )
    )
    (
        value_h_fff,
        value_h_ff_lambda,
        value_h_f_lambda2,
        value_h_lambda3,
        value_h_f_lambda,
        value_h_lambda2,
        value_h_lambda,
    ) = partials
    lambda_f, lambda_ff, lambda_fff = multiplier
    contributions = (
        value_h_fff,
        3.0 * value_h_ff_lambda * lambda_f,
        3.0 * value_h_f_lambda2 * lambda_f**2,
        value_h_lambda3 * lambda_f**3,
        3.0 * value_h_f_lambda * lambda_ff,
        3.0 * value_h_lambda2 * lambda_f * lambda_ff,
        value_h_lambda * lambda_fff,
    )
    response = float(math.fsum(contributions))
    closed = bool(
        math.isfinite(response)
        and all(math.isfinite(value) for value in contributions)
    )
    return Chapter6WLCOneHighEnvelopeThirdResponse(
        multiplier_derivatives=multiplier,  # type: ignore[arg-type]
        signed_contributions=contributions,
        response=response,
        high_multiplier_derivatives_required=0,
        one_high_envelope_identity_closed=closed,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_one_high_envelope_third_response_closed"
            if closed
            else "chapter6_wlc_one_high_envelope_third_response_not_closed"
        ),
    )


def _arb_zero_matrix(size: int, arb_mat: Any) -> Any:
    return arb_mat(size, size)


def _arb_identity_matrix(size: int, arb_mat: Any) -> Any:
    identity = arb_mat(size, size)
    for index in range(size):
        identity[index, index] = 1
    return identity


def _arb_matrix_series_product(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
    arb_mat: Any,
) -> tuple[Any, ...]:
    order = min(len(left), len(right)) - 1
    size = left[0].nrows()
    coefficients = []
    for coefficient_order in range(order + 1):
        coefficient = _arb_zero_matrix(size, arb_mat)
        for left_order in range(coefficient_order + 1):
            coefficient += (
                left[left_order]
                * right[coefficient_order - left_order]
            )
        coefficients.append(coefficient)
    return tuple(coefficients)


def _arb_resolvent_series(
    transfer: tuple[Any, ...],
    arb_mat: Any,
) -> tuple[Any, ...]:
    size = transfer[0].nrows()
    base = (_arb_identity_matrix(size, arb_mat) - transfer[0]).inv()
    coefficients = [base]
    for coefficient_order in range(1, len(transfer)):
        forcing = _arb_zero_matrix(size, arb_mat)
        for transfer_order in range(1, coefficient_order + 1):
            forcing += (
                transfer[transfer_order]
                * coefficients[coefficient_order - transfer_order]
            )
        coefficients.append(base * forcing)
    return tuple(coefficients)


def _arb_lift_one_high_blocks(
    common_blocks: tuple[Any, ...],
    high_direction: Any,
    arb_mat: Any,
) -> tuple[Any, ...]:
    size = common_blocks[0].nrows()
    lifted = []
    for order, common in enumerate(common_blocks):
        coefficient = arb_mat(2 * size, 2 * size)
        for row in range(size):
            for column in range(size):
                coefficient[row, column] = common[row, column]
                coefficient[size + row, size + column] = (
                    common[row, column]
                )
                if order == 0:
                    coefficient[row, size + column] = (
                        high_direction[row, column]
                    )
        lifted.append(coefficient)
    return tuple(lifted)


def _arb_extract_square_block(
    matrix: Any,
    *,
    row_offset: int,
    column_offset: int,
    size: int,
    arb_mat: Any,
) -> Any:
    block = arb_mat(size, size)
    for row in range(size):
        for column in range(size):
            block[row, column] = matrix[
                row_offset + row,
                column_offset + column,
            ]
    return block


def _arb_matrix_from_binary64(values: np.ndarray, arb_mat: Any) -> Any:
    rows, columns = values.shape
    matrix = arb_mat(rows, columns)
    for row in range(rows):
        for column in range(columns):
            matrix[row, column] = chapter6_enclose_binary64(
                float(values[row, column])
            )
    return matrix


def _subtract_arb_diagonal(
    matrix: Any,
    shift: Any,
    arb_mat: Any,
) -> Any:
    result = arb_mat(matrix.nrows(), matrix.ncols())
    for row in range(matrix.nrows()):
        for column in range(matrix.ncols()):
            result[row, column] = matrix[row, column]
        result[row, row] -= shift
    return result


def evaluate_chapter6_arb_source_correlated_one_high_jet(
    *,
    generator: object,
    common_gaunt_matrix: object,
    common_interaction_weight: float,
    high_gaunt_matrix: object,
    high_interaction_weight: float,
    fixed_mass_jet: object,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    precision_bits: int = 128,
) -> Chapter6ArbCorrelatedOneHighJet:
    """Wire a source and a certified common fixed-mass path to one high mode."""

    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
        Chapter6ArbFixedMassP2Jet,
    )

    if (
        not isinstance(fixed_mass_jet, Chapter6ArbFixedMassP2Jet)
        or not fixed_mass_jet.closed
        or len(fixed_mass_jet.multiplier_coefficient_balls) < 4
    ):
        raise ValueError(
            "fixed_mass_jet must be a closed common-path jet through order three"
        )
    generator_values = _symmetric_matrix(generator, "generator")
    common_values = _symmetric_matrix(
        common_gaunt_matrix,
        "common_gaunt_matrix",
    )
    high_values = _symmetric_matrix(
        high_gaunt_matrix,
        "high_gaunt_matrix",
    )
    if (
        common_values.shape != generator_values.shape
        or high_values.shape != generator_values.shape
    ):
        raise ValueError("source Gaunt matrices must match the generator")
    common_weight = _positive_real(
        common_interaction_weight,
        "common_interaction_weight",
    )
    high_weight = _positive_real(
        high_interaction_weight,
        "high_interaction_weight",
    )
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(
        target_molecular_density,
        "target_molecular_density",
    )
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or int(precision_bits) < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)
    if not fixed_mass_jet.target_molecular_density_ball.contains(density):
        raise ValueError(
            "target_molecular_density must match the fixed-mass common path"
        )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        generator_ball = _arb_matrix_from_binary64(
            generator_values,
            arb_mat,
        )
        common_ball = _arb_matrix_from_binary64(common_values, arb_mat)
        high_ball = _arb_matrix_from_binary64(high_values, arb_mat)
        common_direction = (
            common_ball
            * -chapter6_enclose_binary64(common_weight).sqrt()
        )
        high_direction = (
            high_ball
            * -chapter6_enclose_binary64(high_weight).sqrt()
        )
        multipliers = fixed_mass_jet.multiplier_coefficient_balls
        blocks = [
            _subtract_arb_diagonal(
                generator_ball,
                multipliers[0],
                arb_mat,
            ),
            _subtract_arb_diagonal(
                common_direction,
                multipliers[1],
                arb_mat,
            ),
        ]
        for order in (2, 3):
            blocks.append(
                _subtract_arb_diagonal(
                    _arb_zero_matrix(generator_ball.nrows(), arb_mat),
                    multipliers[order],
                    arb_mat,
                )
            )
        activity_ball = chapter6_enclose_binary64(activity)
        density_ball = chapter6_enclose_binary64(density)
    finally:
        ctx.prec = previous

    return evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=tuple(blocks),
        high_direction_ball=high_direction,
        activity_ball=activity_ball,
        molecular_density_ball=density_ball,
        spectral_gap_lower=gap,
        precision_bits=precision,
    )


def _arb_lift_ordered_two_insertion_blocks(
    blocks: tuple[Any, ...],
    first_direction: Any,
    second_direction: Any,
    arb_mat: Any,
) -> tuple[Any, ...]:
    """Lift a common path with one ordered pair of constant insertions."""

    size = blocks[0].nrows()
    lifted = []
    for order, block in enumerate(blocks):
        coefficient = arb_mat(3 * size, 3 * size)
        for diagonal_block in range(3):
            offset = diagonal_block * size
            for row in range(size):
                for column in range(size):
                    coefficient[offset + row, offset + column] = block[
                        row,
                        column,
                    ]
        if order == 0:
            for row in range(size):
                for column in range(size):
                    coefficient[row, size + column] = first_direction[
                        row,
                        column,
                    ]
                    coefficient[size + row, 2 * size + column] = (
                        second_direction[row, column]
                    )
        lifted.append(coefficient)
    return tuple(lifted)


def _arb_scalar_series_product(
    first: tuple[Any, ...],
    second: tuple[Any, ...],
    arb: Any,
) -> tuple[Any, ...]:
    if len(first) != len(second):
        raise ValueError("scalar series must have the same order")
    return tuple(
        sum(
            (
                first[index] * second[order - index]
                for index in range(order + 1)
            ),
            arb(0),
        )
        for order in range(len(first))
    )


def _arb_scalar_series_inverse(
    coefficients: tuple[Any, ...],
    arb: Any,
) -> tuple[Any, ...]:
    if not coefficients or coefficients[0].contains(0):
        raise RuntimeError("scalar series constant term must exclude zero")
    inverse = [arb(1) / coefficients[0]]
    for order in range(1, len(coefficients)):
        known = sum(
            (
                coefficients[index] * inverse[order - index]
                for index in range(1, order + 1)
            ),
            arb(0),
        )
        inverse.append(-known / coefficients[0])
    return tuple(inverse)


def _arb_dense_ordered_two_insertion_aggregate_series(
    *,
    blocks: tuple[Any, ...],
    first_direction: Any,
    second_direction: Any,
    precision_bits: int,
    arb_mat: Any,
    output_row: int = 0,
    output_column: int = 0,
) -> tuple[tuple[Any, ...], bool]:
    size = blocks[0].nrows()
    for value, name in (
        (output_row, "output_row"),
        (output_column, "output_column"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < size
        ):
            raise ValueError(f"{name} must index the coefficient matrix")
    lifted = _arb_lift_ordered_two_insertion_blocks(
        blocks,
        first_direction,
        second_direction,
        arb_mat,
    )
    exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        lifted,
        contour_length_ball=_load_flint()[0](1),
        precision_bits=precision_bits,
    )
    resolvent = _arb_resolvent_series(
        exponential.coefficient_blocks,
        arb_mat,
    )
    aggregate = tuple(
        _arb_extract_square_block(
            coefficient,
            row_offset=0,
            column_offset=2 * size,
            size=size,
            arb_mat=arb_mat,
        )[output_row, output_column]
        for coefficient in resolvent
    )
    finite = bool(
        exponential.closed
        and all(value.is_finite() for value in aggregate)
        and all(
            entry.is_finite()
            for coefficient in resolvent
            for row in range(coefficient.nrows())
            for entry in (
                coefficient[row, column]
                for column in range(coefficient.ncols())
            )
        )
    )
    return aggregate, finite


def _arb_ordered_two_insertion_aggregate_series(
    *,
    blocks: tuple[Any, ...],
    first_direction: Any,
    second_direction: Any,
    precision_bits: int,
    arb_mat: Any,
) -> tuple[tuple[Any, ...], bool]:
    del arb_mat
    result = (
        evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
            common_generator_coefficient_blocks=blocks,
            first_direction_ball=first_direction,
            second_direction_ball=second_direction,
            precision_bits=precision_bits,
        )
    )
    return result.aggregate_series, result.closed


def evaluate_chapter6_arb_correlated_two_high_second_jet(
    *,
    common_generator_coefficient_blocks: object,
    first_high_direction_ball: object,
    second_high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    precision_bits: int = 128,
    certified_mass_susceptibility_ball: object | None = None,
) -> Chapter6ArbCorrelatedTwoHighSecondJet:
    """Enclose ``D_f^2 D_h D_k F`` by fixed-mass Schur reduction.

    Along an already constrained common path ``lambda(f)``, write ``A`` for
    the fixed-multiplier aggregate functional.  Eliminating the scalar mass
    multiplier gives the exact identity

    ``F_hk = A_hk - A_hlambda A_klambda / A_lambdalambda``.

    Every ``A_ij`` series is evaluated by summing both ordered insertion paths
    inside the complete all-length resolvent before taking absolute values.
    """

    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)
    arb, arb_mat, ctx = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        common_generator_coefficient_blocks,
        arb_mat,
    )
    if len(blocks) != 3:
        raise ValueError(
            "common_generator_coefficient_blocks must contain orders zero "
            "through two"
        )
    size = blocks[0].nrows()
    for direction, name in (
        (first_high_direction_ball, "first_high_direction_ball"),
        (second_high_direction_ball, "second_high_direction_ball"),
    ):
        if (
            not isinstance(direction, arb_mat)
            or direction.nrows() != size
            or direction.ncols() != size
        ):
            raise ValueError(f"{name} must match the common generator")
    for value, name in (
        (activity_ball, "activity_ball"),
        (molecular_density_ball, "molecular_density_ball"),
    ):
        if (
            not isinstance(value, arb)
            or not value.is_finite()
            or float(value.lower()) <= 0.0
        ):
            raise ValueError(f"{name} must be a finite positive Arb scalar")

    previous = ctx.prec
    try:
        ctx.prec = precision
        mass_direction = arb_mat(size, size)
        for diagonal in range(size):
            mass_direction[diagonal, diagonal] = -arb(1)

        def symmetric_series(
            first: Any,
            second: Any,
            *,
            identical_insertions: bool = False,
        ) -> tuple[
            tuple[Any, ...],
            bool,
        ]:
            forward, forward_closed = (
                _arb_ordered_two_insertion_aggregate_series(
                    blocks=blocks,
                    first_direction=first,
                    second_direction=second,
                    precision_bits=precision,
                    arb_mat=arb_mat,
                )
            )
            scale = activity_ball / molecular_density_ball
            if identical_insertions:
                return (
                    tuple(2 * scale * value for value in forward),
                    forward_closed,
                )
            reverse, reverse_closed = (
                _arb_ordered_two_insertion_aggregate_series(
                    blocks=blocks,
                    first_direction=second,
                    second_direction=first,
                    precision_bits=precision,
                    arb_mat=arb_mat,
                )
            )
            return (
                tuple(scale * (left + right) for left, right in zip(
                    forward,
                    reverse,
                )),
                bool(forward_closed and reverse_closed),
            )

        direct, direct_closed = symmetric_series(
            first_high_direction_ball,
            second_high_direction_ball,
        )
        first_mass, first_mass_closed = symmetric_series(
            first_high_direction_ball,
            mass_direction,
        )
        second_mass, second_mass_closed = symmetric_series(
            second_high_direction_ball,
            mass_direction,
        )
        susceptibility, susceptibility_closed = symmetric_series(
            mass_direction,
            mass_direction,
            identical_insertions=True,
        )
        certified_used = certified_mass_susceptibility_ball is not None
        certified_overlap = not certified_used
        if certified_used:
            certified = certified_mass_susceptibility_ball
            if (
                not isinstance(certified, arb)
                or not certified.is_finite()
                or float(certified.lower()) <= 0.0
            ):
                raise ValueError(
                    "certified_mass_susceptibility_ball must be a finite "
                    "positive Arb scalar"
                )
            if not susceptibility[0].overlaps(certified):
                raise RuntimeError(
                    "certified mass susceptibility does not overlap the "
                    "resolvent enclosure"
                )
            susceptibility = (
                susceptibility[0].intersection(certified),
                *susceptibility[1:],
            )
            certified_overlap = True
        susceptibility_inverse = _arb_scalar_series_inverse(
            susceptibility,
            arb,
        )
        correction = _arb_scalar_series_product(
            _arb_scalar_series_product(first_mass, second_mass, arb),
            susceptibility_inverse,
            arb,
        )
        fixed_mass = tuple(
            left - right for left, right in zip(direct, correction)
        )
        second_derivative = math.factorial(2) * fixed_mass[2]
        values = (
            *direct,
            *first_mass,
            *second_mass,
            *susceptibility,
            *fixed_mass,
            second_derivative,
        )
        finite = bool(all(value.is_finite() for value in values))
        maximum_radius = max(float(value.rad()) for value in values)
    finally:
        ctx.prec = previous

    spectral_radius = math.nextafter(math.exp(-gap), math.inf)
    infinite = bool(0.0 < spectral_radius < 1.0)
    ordered = bool(
        direct_closed
        and first_mass_closed
        and second_mass_closed
        and susceptibility_closed
    )
    schur = bool(
        ordered
        and finite
        and float(susceptibility[0].lower()) > 0.0
        and second_derivative.is_finite()
    )
    return Chapter6ArbCorrelatedTwoHighSecondJet(
        order=2,
        block_size=size,
        precision_bits=precision,
        spectral_gap_lower=gap,
        direct_two_high_series=direct,
        first_high_mass_series=first_mass,
        second_high_mass_series=second_mass,
        mass_susceptibility_series=susceptibility,
        fixed_mass_two_high_series=fixed_mass,
        mass_susceptibility_ball=susceptibility[0],
        fixed_mass_second_common_derivative_ball=second_derivative,
        maximum_output_radius=maximum_radius,
        certified_mass_susceptibility_used=certified_used,
        certified_mass_susceptibility_overlap=certified_overlap,
        ordered_two_insertion_paths_enclosed=ordered,
        aggregate_resolvent_series_enclosed=ordered,
        fixed_mass_schur_complement_enclosed=schur,
        infinite_length_sum_certified=infinite,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_correlated_two_high_second_jet_closed"
            if schur and infinite
            else "chapter6_arb_correlated_two_high_second_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_correlated_two_high_quadratic_tensor(
    *,
    common_generator_block_families: object,
    first_high_direction_ball: object,
    second_high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    precision_bits: int = 128,
    certified_mass_susceptibility_ball: object | None = None,
) -> Chapter6ArbCorrelatedTwoHighQuadraticTensor:
    """Reconstruct ``T(h,k,.,.)`` from checked P2468 common paths."""

    try:
        families = tuple(common_generator_block_families)
    except TypeError as error:
        raise TypeError(
            "common_generator_block_families must be a sequence"
        ) from error
    quadratic_frame = chapter6_p2468_anchored_quadratic_frame()
    cubic_frame = chapter6_p2468_anchored_cubic_frame()
    if len(families) == quadratic_frame.component_count:
        family_by_direction = dict(zip(
            quadratic_frame.directions,
            families,
        ))
    elif len(families) == cubic_frame.component_count:
        family_by_direction = dict(zip(cubic_frame.directions, families))
    else:
        raise ValueError(
            "common_generator_block_families must match the anchored "
            "P2468 quadratic or cubic frame"
        )
    if any(
        direction not in family_by_direction
        for direction in quadratic_frame.directions
    ):
        raise RuntimeError(
            "anchored quadratic directions left the checked common frame"
        )
    jets = tuple(
        evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=tuple(
                family_by_direction[direction]
            )[:3],
            first_high_direction_ball=first_high_direction_ball,
            second_high_direction_ball=second_high_direction_ball,
            activity_ball=activity_ball,
            molecular_density_ball=molecular_density_ball,
            spectral_gap_lower=spectral_gap_lower,
            precision_bits=precision_bits,
            certified_mass_susceptibility_ball=(
                certified_mass_susceptibility_ball
            ),
        )
        for direction in quadratic_frame.directions
    )
    every_jet = bool(
        len(jets) == quadratic_frame.component_count
        and all(jet.closed for jet in jets)
    )
    tensor = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(
            jet.fixed_mass_second_common_derivative_ball
            for jet in jets
        ),
        frame=quadratic_frame,
    )
    maximum_directional = math.nextafter(
        max(
            float(
                abs(
                    jet.fixed_mass_second_common_derivative_ball
                ).upper()
            )
            for jet in jets
        ),
        math.inf,
    )
    base_response_upper = math.nextafter(
        max(
            float(abs(jet.fixed_mass_two_high_series[0]).upper())
            for jet in jets
        ),
        math.inf,
    )
    every_base_response = bool(
        every_jet
        and all(
            jet.fixed_mass_two_high_series[0].is_finite()
            for jet in jets
        )
        and math.isfinite(base_response_upper)
        and base_response_upper >= 0.0
    )
    frobenius = tensor.frobenius_norm_upper_bound
    enclosed = bool(
        every_jet
        and every_base_response
        and tensor.closed
        and math.isfinite(frobenius)
        and frobenius >= 0.0
        and math.isfinite(maximum_directional)
        and maximum_directional >= 0.0
    )
    return Chapter6ArbCorrelatedTwoHighQuadraticTensor(
        direction_count=len(jets),
        precision_bits=int(precision_bits),
        spectral_gap_lower=float(spectral_gap_lower),
        directional_jets=jets,
        tensor=tensor,
        fixed_slot_low_pair_frobenius_upper=frobenius,
        uniform_fixed_mass_base_response_upper=base_response_upper,
        maximum_directional_response_upper=maximum_directional,
        every_directional_jet_enclosed=every_jet,
        every_base_response_enclosed=every_base_response,
        two_high_quadratic_tensor_enclosed=enclosed,
        full_p2468_ball_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_correlated_two_high_quadratic_tensor_enclosed"
            if enclosed
            else "chapter6_arb_correlated_two_high_quadratic_tensor_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_correlated_one_high_second_jet(
    *,
    generator_coefficient_blocks: object,
    high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    precision_bits: int = 128,
    output_row: int = 0,
    output_column: int = 0,
) -> Chapter6ArbCorrelatedOneHighSecondJet:
    """Enclose ``D_h D_f^2 F`` after summing every chain length.

    The high derivative is taken before the fixed-mass envelope reduction.
    Consequently only the already substituted common multiplier path is
    needed; derivatives of the multiplier containing the high direction
    cancel exactly.
    """

    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)
    arb, arb_mat, ctx = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        generator_coefficient_blocks,
        arb_mat,
    )
    if len(blocks) != 3:
        raise ValueError(
            "generator_coefficient_blocks must contain orders zero through two"
        )
    size = blocks[0].nrows()
    for value, name in (
        (output_row, "output_row"),
        (output_column, "output_column"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < size
        ):
            raise ValueError(f"{name} must index the coefficient matrix")
    if (
        not isinstance(high_direction_ball, arb_mat)
        or high_direction_ball.nrows() != size
        or high_direction_ball.ncols() != size
    ):
        raise ValueError(
            "high_direction_ball must be an Arb matrix matching the blocks"
        )
    for value, name in (
        (activity_ball, "activity_ball"),
        (molecular_density_ball, "molecular_density_ball"),
    ):
        if (
            not isinstance(value, arb)
            or not value.is_finite()
            or float(value.lower()) <= 0.0
        ):
            raise ValueError(f"{name} must be a finite positive Arb scalar")

    previous = ctx.prec
    try:
        ctx.prec = precision
        lifted_blocks = _arb_lift_one_high_blocks(
            blocks,
            high_direction_ball,
            arb_mat,
        )
        exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            lifted_blocks,
            contour_length_ball=arb(1),
            precision_bits=precision,
        )
        transfer = tuple(
            _arb_extract_square_block(
                coefficient,
                row_offset=0,
                column_offset=0,
                size=size,
                arb_mat=arb_mat,
            )
            for coefficient in exponential.coefficient_blocks
        )
        transfer_high = tuple(
            _arb_extract_square_block(
                coefficient,
                row_offset=0,
                column_offset=size,
                size=size,
                arb_mat=arb_mat,
            )
            for coefficient in exponential.coefficient_blocks
        )
        resolvent = _arb_resolvent_series(transfer, arb_mat)
        correlated = _arb_matrix_series_product(
            _arb_matrix_series_product(
                resolvent,
                transfer_high,
                arb_mat,
            ),
            resolvent,
            arb_mat,
        )
        coefficient = (
            activity_ball
            * correlated[2][output_row, output_column]
            / molecular_density_ball
        )
        derivative = math.factorial(2) * coefficient
        certificate_matrices = (
            *transfer,
            *transfer_high,
            *resolvent,
            *correlated,
        )
        entries = tuple(
            matrix[row, column]
            for matrix in certificate_matrices
            for row in range(size)
            for column in range(size)
        ) + (derivative,)
        finite = bool(all(value.is_finite() for value in entries))
        maximum_radius = max(float(value.rad()) for value in entries)
    finally:
        ctx.prec = previous

    spectral_radius = math.nextafter(math.exp(-gap), math.inf)
    infinite = bool(0.0 < spectral_radius < 1.0)
    resolvent_closed = bool(
        finite
        and all(
            coefficient.nrows() == size and coefficient.ncols() == size
            for coefficient in resolvent
        )
    )
    enclosed = bool(
        exponential.closed
        and resolvent_closed
        and infinite
        and derivative.is_finite()
    )
    return Chapter6ArbCorrelatedOneHighSecondJet(
        order=2,
        block_size=size,
        precision_bits=precision,
        spectral_gap_lower=gap,
        transfer_spectral_radius_upper_bound=spectral_radius,
        normalized_one_high_second_derivative_ball=derivative,
        maximum_output_radius=maximum_radius,
        high_multiplier_derivatives_required=0,
        doubled_exponential_jet_enclosed=exponential.closed,
        aggregate_resolvent_series_enclosed=resolvent_closed,
        infinite_length_sum_certified=infinite,
        correlated_one_high_jet_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_correlated_one_high_second_jet_closed"
            if enclosed
            else "chapter6_arb_correlated_one_high_second_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_correlated_one_high_jet(
    *,
    generator_coefficient_blocks: object,
    high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    precision_bits: int = 128,
    output_row: int = 0,
    output_column: int = 0,
) -> Chapter6ArbCorrelatedOneHighJet:
    """Enclose ``D_h D_f^3 F`` after summing every chain length.

    The input coefficient blocks are the Taylor coefficients through order
    three of the already substituted common path
    ``G(f)-lambda(f) I``.  The high derivative is taken at fixed multiplier.
    """

    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)
    arb, arb_mat, ctx = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        generator_coefficient_blocks,
        arb_mat,
    )
    if len(blocks) != 4:
        raise ValueError(
            "generator_coefficient_blocks must contain orders zero through three"
        )
    size = blocks[0].nrows()
    for value, name in (
        (output_row, "output_row"),
        (output_column, "output_column"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < size
        ):
            raise ValueError(f"{name} must index the coefficient matrix")
    if (
        not isinstance(high_direction_ball, arb_mat)
        or high_direction_ball.nrows() != size
        or high_direction_ball.ncols() != size
    ):
        raise ValueError(
            "high_direction_ball must be an Arb matrix matching the blocks"
        )
    for value, name in (
        (activity_ball, "activity_ball"),
        (molecular_density_ball, "molecular_density_ball"),
    ):
        if (
            not isinstance(value, arb)
            or not value.is_finite()
            or float(value.lower()) <= 0.0
        ):
            raise ValueError(f"{name} must be a finite positive Arb scalar")

    previous = ctx.prec
    try:
        ctx.prec = precision
        lifted_blocks = _arb_lift_one_high_blocks(
            blocks,
            high_direction_ball,
            arb_mat,
        )
        exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            lifted_blocks,
            contour_length_ball=arb(1),
            precision_bits=precision,
        )
        transfer = tuple(
            _arb_extract_square_block(
                coefficient,
                row_offset=0,
                column_offset=0,
                size=size,
                arb_mat=arb_mat,
            )
            for coefficient in exponential.coefficient_blocks
        )
        transfer_high = tuple(
            _arb_extract_square_block(
                coefficient,
                row_offset=0,
                column_offset=size,
                size=size,
                arb_mat=arb_mat,
            )
            for coefficient in exponential.coefficient_blocks
        )
        resolvent = _arb_resolvent_series(transfer, arb_mat)
        correlated = _arb_matrix_series_product(
            _arb_matrix_series_product(
                resolvent,
                transfer_high,
                arb_mat,
            ),
            resolvent,
            arb_mat,
        )
        coefficient = (
            activity_ball
            * correlated[3][output_row, output_column]
            / molecular_density_ball
        )
        derivative = math.factorial(3) * coefficient
        certificate_matrices = (
            *transfer,
            *transfer_high,
            *resolvent,
            *correlated,
        )
        entries = tuple(
            matrix[row, column]
            for matrix in certificate_matrices
            for row in range(size)
            for column in range(size)
        ) + (derivative,)
        finite = bool(all(value.is_finite() for value in entries))
        maximum_radius = max(float(value.rad()) for value in entries)
    finally:
        ctx.prec = previous

    spectral_radius = math.nextafter(math.exp(-gap), math.inf)
    infinite = bool(0.0 < spectral_radius < 1.0)
    resolvent_closed = bool(
        finite
        and all(
            coefficient.nrows() == size and coefficient.ncols() == size
            for coefficient in resolvent
        )
    )
    enclosed = bool(
        exponential.closed
        and resolvent_closed
        and infinite
        and derivative.is_finite()
    )
    return Chapter6ArbCorrelatedOneHighJet(
        order=3,
        block_size=size,
        precision_bits=precision,
        spectral_gap_lower=gap,
        transfer_spectral_radius_upper_bound=spectral_radius,
        normalized_one_high_third_derivative_ball=derivative,
        maximum_output_radius=maximum_radius,
        high_multiplier_derivatives_required=0,
        doubled_exponential_jet_enclosed=exponential.closed,
        aggregate_resolvent_series_enclosed=resolvent_closed,
        infinite_length_sum_certified=infinite,
        correlated_one_high_jet_enclosed=enclosed,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_correlated_one_high_jet_closed"
            if enclosed
            else "chapter6_arb_correlated_one_high_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_correlated_one_high_center_tensor(
    *,
    generator_ball: object,
    common_direction_balls: object,
    multiplier_coefficient_families: object,
    high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    frame: Chapter6SymmetricCubicFrame,
    precision_bits: int = 128,
) -> Chapter6ArbCorrelatedOneHighTensor:
    """Build center common paths from validated fixed-mass multiplier jets.

    Each multiplier family contains the Taylor coefficients
    ``lambda_0,...,lambda_3`` for the corresponding normalized common
    direction. The common generator path is

    ``G + f V - lambda(f) I``.
    """

    if not isinstance(frame, Chapter6SymmetricCubicFrame):
        raise TypeError("frame must be a Chapter6SymmetricCubicFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    try:
        directions = tuple(common_direction_balls)
        multiplier_families = tuple(multiplier_coefficient_families)
    except TypeError as error:
        raise TypeError(
            "common directions and multiplier families must be sequences"
        ) from error
    if not (
        len(directions)
        == len(multiplier_families)
        == frame.component_count
    ):
        raise ValueError(
            "common directions and multiplier families must match the frame"
        )

    arb, arb_mat, ctx = _load_flint()
    if (
        not isinstance(generator_ball, arb_mat)
        or generator_ball.nrows() == 0
        or generator_ball.nrows() != generator_ball.ncols()
    ):
        raise ValueError("generator_ball must be a nonempty square Arb matrix")
    size = generator_ball.nrows()
    if (
        not isinstance(high_direction_ball, arb_mat)
        or high_direction_ball.nrows() != size
        or high_direction_ball.ncols() != size
    ):
        raise ValueError(
            "high_direction_ball must be an Arb matrix matching the generator"
        )

    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        block_families = []
        for index, (direction, raw_coefficients) in enumerate(
            zip(directions, multiplier_families)
        ):
            if (
                not isinstance(direction, arb_mat)
                or direction.nrows() != size
                or direction.ncols() != size
            ):
                raise ValueError(
                    f"common_direction_balls[{index}] must match the generator"
                )
            try:
                coefficients = tuple(raw_coefficients)
            except TypeError as error:
                raise TypeError(
                    f"multiplier_coefficient_families[{index}] "
                    "must be a sequence"
                ) from error
            if (
                len(coefficients) != 4
                or any(
                    not isinstance(value, arb) or not value.is_finite()
                    for value in coefficients
                )
            ):
                raise ValueError(
                    f"multiplier_coefficient_families[{index}] "
                    "must contain four finite Arb scalars"
                )

            blocks = []
            for order in range(4):
                block = arb_mat(size, size)
                source = generator_ball if order == 0 else (
                    direction if order == 1 else None
                )
                if source is not None:
                    for row in range(size):
                        for column in range(size):
                            block[row, column] = source[row, column]
                for diagonal in range(size):
                    block[diagonal, diagonal] -= coefficients[order]
                blocks.append(block)
            block_families.append(tuple(blocks))
    finally:
        ctx.prec = previous

    return evaluate_chapter6_arb_correlated_one_high_tensor(
        common_generator_block_families=tuple(block_families),
        high_direction_ball=high_direction_ball,
        activity_ball=activity_ball,
        molecular_density_ball=molecular_density_ball,
        spectral_gap_lower=spectral_gap_lower,
        frame=frame,
        precision_bits=precision_bits,
    )


def evaluate_chapter6_arb_correlated_one_high_quadratic_tensor(
    *,
    common_generator_block_families: object,
    high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    frame: Chapter6SymmetricQuadraticFrame,
    precision_bits: int = 128,
) -> Chapter6ArbCorrelatedOneHighQuadraticTensor:
    """Reconstruct ``D_hD_f^2F`` over the common low-mode frame."""

    if not isinstance(frame, Chapter6SymmetricQuadraticFrame):
        raise TypeError("frame must be a Chapter6SymmetricQuadraticFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        families = tuple(common_generator_block_families)
    except TypeError as error:
        raise TypeError(
            "common_generator_block_families must be a sequence"
        ) from error
    if len(families) != frame.component_count:
        raise ValueError(
            "common_generator_block_families must match the quadratic frame"
        )
    jets = tuple(
        evaluate_chapter6_arb_correlated_one_high_second_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=high_direction_ball,
            activity_ball=activity_ball,
            molecular_density_ball=molecular_density_ball,
            spectral_gap_lower=spectral_gap_lower,
            precision_bits=precision_bits,
        )
        for blocks in families
    )
    every_jet = bool(
        len(jets) == frame.component_count
        and all(jet.closed for jet in jets)
    )
    tensor = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(
            jet.normalized_one_high_second_derivative_ball
            for jet in jets
        ),
        frame=frame,
    )
    maximum_directional = math.nextafter(
        max(
            float(
                abs(
                    jet.normalized_one_high_second_derivative_ball
                ).upper()
            )
            for jet in jets
        ),
        math.inf,
    )
    embedded_cubic = math.nextafter(
        math.sqrt(3.0) * tensor.frobenius_norm_upper_bound,
        math.inf,
    )
    enclosed = bool(
        every_jet
        and tensor.closed
        and math.isfinite(embedded_cubic)
        and embedded_cubic >= tensor.frobenius_norm_upper_bound
        and math.isfinite(maximum_directional)
        and maximum_directional >= 0.0
    )
    return Chapter6ArbCorrelatedOneHighQuadraticTensor(
        direction_count=frame.component_count,
        precision_bits=int(precision_bits),
        spectral_gap_lower=float(spectral_gap_lower),
        directional_jets=jets,
        tensor=tensor,
        embedded_cubic_frobenius_upper=embedded_cubic,
        maximum_directional_response_upper=maximum_directional,
        every_directional_jet_enclosed=every_jet,
        one_high_correlated_tensor_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_correlated_one_high_quadratic_tensor_enclosed"
            if enclosed
            else "chapter6_arb_correlated_one_high_quadratic_tensor_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_correlated_one_high_tensor(
    *,
    common_generator_block_families: object,
    high_direction_ball: object,
    activity_ball: object,
    molecular_density_ball: object,
    spectral_gap_lower: float,
    frame: Chapter6SymmetricCubicFrame,
    precision_bits: int = 128,
) -> Chapter6ArbCorrelatedOneHighTensor:
    """Reconstruct the one-high trilinear response from common paths."""

    if not isinstance(frame, Chapter6SymmetricCubicFrame):
        raise TypeError("frame must be a Chapter6SymmetricCubicFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        families = tuple(common_generator_block_families)
    except TypeError as error:
        raise TypeError(
            "common_generator_block_families must be a sequence"
        ) from error
    if len(families) != frame.component_count:
        raise ValueError(
            "common_generator_block_families must match the cubic frame"
        )
    jets = tuple(
        evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=high_direction_ball,
            activity_ball=activity_ball,
            molecular_density_ball=molecular_density_ball,
            spectral_gap_lower=spectral_gap_lower,
            precision_bits=precision_bits,
        )
        for blocks in families
    )
    every_jet = bool(
        len(jets) == frame.component_count
        and all(jet.closed for jet in jets)
    )
    tensor = evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
        tuple(
            jet.normalized_one_high_third_derivative_ball
            for jet in jets
        ),
        frame=frame,
    )
    maximum_directional = math.nextafter(
        max(
            float(
                abs(
                    jet.normalized_one_high_third_derivative_ball
                ).upper()
            )
            for jet in jets
        ),
        math.inf,
    )
    # A fixed high slot gives a low-mode cubic tensor. In the symmetric
    # fourth tensor the high index occupies four slots, so ||T||^2 gains 4.
    embedded_fourth = math.nextafter(
        2.0 * tensor.frobenius_norm_upper_bound,
        math.inf,
    )
    enclosed = bool(
        every_jet
        and tensor.closed
        and math.isfinite(embedded_fourth)
        and embedded_fourth >= tensor.frobenius_norm_upper_bound
        and math.isfinite(maximum_directional)
        and maximum_directional >= 0.0
    )
    return Chapter6ArbCorrelatedOneHighTensor(
        direction_count=frame.component_count,
        precision_bits=int(precision_bits),
        spectral_gap_lower=float(spectral_gap_lower),
        directional_jets=jets,
        tensor=tensor,
        embedded_fourth_frobenius_upper=embedded_fourth,
        maximum_directional_response_upper=maximum_directional,
        every_directional_jet_enclosed=every_jet,
        one_high_correlated_tensor_enclosed=enclosed,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_correlated_one_high_tensor_enclosed"
            if enclosed
            else "chapter6_arb_correlated_one_high_tensor_not_enclosed"
        ),
    )
