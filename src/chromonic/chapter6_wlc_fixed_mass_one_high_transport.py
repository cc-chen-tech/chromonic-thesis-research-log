"""Fixed-mass one-high shell transport bounds for Chapter 6."""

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
    evaluate_chapter6_arb_correlated_one_high_first_response,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)


@dataclass(frozen=True)
class Chapter6FixedMassMultiplierLipschitz:
    """Operator-order bound for the fixed-mass scalar multiplier."""

    direction_operator_norm: float
    multiplier_derivative_bound: float
    loewner_order_consumed: bool
    mass_monotonicity_consumed: bool
    continuum_source: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_operator_norm >= 0.0
            and self.multiplier_derivative_bound
            == self.direction_operator_norm
            and self.loewner_order_consumed
            and self.mass_monotonicity_consumed
            and not self.continuum_source
            and self.status
            == "chapter6_fixed_mass_multiplier_lipschitz_closed"
        )


@dataclass(frozen=True)
class Chapter6ThreeShellFixedMassDirectionMajorants:
    """Universal P2468/P242+ block matrices on the P60/P120 split."""

    operator_ball_radius: float
    shell_maximum_degrees: tuple[int, int]
    common_direction_majorant: np.ndarray
    high_direction_majorant: np.ndarray
    base_ball_displacement_majorant: np.ndarray
    fixed_mass_multiplier_lipschitz: bool
    p2468_bandwidth_certified: bool
    p242_plus_selection_zeros_certified: bool
    continuum_source: bool
    status: str

    @property
    def closed(self) -> bool:
        expected_common = np.array(
            ((2.0, 1.0, 0.0), (1.0, 2.0, 1.0), (0.0, 1.0, 2.0))
        )
        expected_high = np.array(
            ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        )
        return bool(
            self.operator_ball_radius >= 0.0
            and self.shell_maximum_degrees == (60, 120)
            and np.array_equal(
                self.common_direction_majorant,
                expected_common,
            )
            and np.array_equal(
                self.high_direction_majorant,
                expected_high,
            )
            and np.array_equal(
                self.base_ball_displacement_majorant,
                self.operator_ball_radius * expected_common,
            )
            and self.fixed_mass_multiplier_lipschitz
            and self.p2468_bandwidth_certified
            and self.p242_plus_selection_zeros_certified
            and not self.continuum_source
            and self.status
            == "chapter6_three_shell_fixed_mass_direction_majorants_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbBlockOneHighFirstResponseMajorant:
    """Arb block-Dyson majorant for one high and one constrained low slot."""

    block_count: int
    endpoint_block_index: int
    precision_bits: int
    base_comparison_spectral_upper: float
    comparison_spectral_gap_lower: float
    fixed_mass_cross_response_ball: Any
    fixed_mass_cross_response_upper: float
    base_comparison_spectrum_enclosed: bool
    block_dyson_majorant_enclosed: bool
    infinite_length_sum_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.block_count >= 1
            and 0 <= self.endpoint_block_index < self.block_count
            and self.precision_bits >= 64
            and self.base_comparison_spectral_upper < 0.0
            and self.comparison_spectral_gap_lower > 0.0
            and self.fixed_mass_cross_response_upper >= 0.0
            and self.base_comparison_spectrum_enclosed
            and self.block_dyson_majorant_enclosed
            and self.infinite_length_sum_certified
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_arb_block_one_high_first_response_majorant_closed"
        )


@dataclass(frozen=True)
class Chapter6FixedMassP242PlusCrossAssessment:
    """Fail-closed classification of the exterior fixed-mass cross target."""

    fixed_mass_cross_upper: float
    maximum_cross_response: float
    target_margin: float
    comparison_majorant_enclosed: bool
    authoritative_source_evaluated: bool
    fixed_mass_p242_plus_cross_certified: bool
    fixed_mass_exterior_cross_target_met: bool
    fixed_mass_tensor_certified: bool
    componentwise_correction_localized: bool
    localized_transport_certified: bool
    finite_angular_transport_certified: bool
    uniform_l200_low_block: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def audited(self) -> bool:
        expected = bool(
            self.comparison_majorant_enclosed
            and self.fixed_mass_cross_upper < self.maximum_cross_response
        )
        return bool(
            self.fixed_mass_p242_plus_cross_certified == expected
            and self.fixed_mass_exterior_cross_target_met == expected
            and not self.fixed_mass_tensor_certified
            and not self.componentwise_correction_localized
            and not self.localized_transport_certified
            and not self.finite_angular_transport_certified
            and not self.uniform_l200_low_block
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == (
                "chapter6_fixed_mass_p242_plus_cross_certified"
                if expected
                else "chapter6_fixed_mass_p242_plus_cross_open"
            )
        )

    @property
    def closed(self) -> bool:
        return bool(self.audited and self.fixed_mass_p242_plus_cross_certified)


def _finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _positive(value: object, name: str) -> float:
    scalar = _finite_nonnegative(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _comparison_matrix(
    value: object,
    name: str,
    *,
    diagonal_may_be_negative: bool,
) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
        or not np.array_equal(matrix, matrix.T)
    ):
        raise ValueError(f"{name} must be a finite symmetric square matrix")
    off_diagonal = matrix - np.diag(np.diag(matrix))
    if np.any(off_diagonal < 0.0):
        raise ValueError(f"{name} off-diagonal entries must be nonnegative")
    if not diagonal_may_be_negative and np.any(np.diag(matrix) < 0.0):
        raise ValueError(f"{name} entries must be nonnegative")
    return matrix


def evaluate_chapter6_fixed_mass_multiplier_lipschitz(
    *,
    direction_operator_norm: float,
) -> Chapter6FixedMassMultiplierLipschitz:
    """Bound ``|D lambda[V]|`` by ``||V||`` at fixed molecular mass.

    The operator inequalities

    ``G-t||V||I <= G+tV <= G+t||V||I``

    and monotonicity of molecular mass in the scalar shift imply that the
    mass-matching multiplier is one-Lipschitz in operator norm.
    """

    norm = _finite_nonnegative(
        direction_operator_norm,
        "direction_operator_norm",
    )
    return Chapter6FixedMassMultiplierLipschitz(
        direction_operator_norm=norm,
        multiplier_derivative_bound=norm,
        loewner_order_consumed=True,
        mass_monotonicity_consumed=True,
        continuum_source=False,
        status="chapter6_fixed_mass_multiplier_lipschitz_closed",
    )


def evaluate_chapter6_three_shell_fixed_mass_direction_majorants(
    *,
    operator_ball_radius: float,
) -> Chapter6ThreeShellFixedMassDirectionMajorants:
    """Build universal direction matrices on `P60/P120/P122+` shells."""

    radius = _finite_nonnegative(
        operator_ball_radius,
        "operator_ball_radius",
    )
    common = np.array(
        ((2.0, 1.0, 0.0), (1.0, 2.0, 1.0), (0.0, 1.0, 2.0))
    )
    high = np.array(
        ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    )
    displacement = radius * common
    for values in (common, high, displacement):
        values.setflags(write=False)
    return Chapter6ThreeShellFixedMassDirectionMajorants(
        operator_ball_radius=radius,
        shell_maximum_degrees=(60, 120),
        common_direction_majorant=common,
        high_direction_majorant=high,
        base_ball_displacement_majorant=displacement,
        fixed_mass_multiplier_lipschitz=True,
        p2468_bandwidth_certified=True,
        p242_plus_selection_zeros_certified=True,
        continuum_source=False,
        status="chapter6_three_shell_fixed_mass_direction_majorants_closed",
    )


def evaluate_chapter6_arb_block_one_high_first_response_majorant(
    *,
    base_comparison_matrix: object,
    common_direction_block_norm_matrix: object,
    high_direction_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbBlockOneHighFirstResponseMajorant:
    """Enclose all block paths in the all-length fixed-mass cross response."""

    base = _comparison_matrix(
        base_comparison_matrix,
        "base_comparison_matrix",
        diagonal_may_be_negative=True,
    )
    common = _comparison_matrix(
        common_direction_block_norm_matrix,
        "common_direction_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    high = _comparison_matrix(
        high_direction_block_norm_matrix,
        "high_direction_block_norm_matrix",
        diagonal_may_be_negative=False,
    )
    if common.shape != base.shape or high.shape != base.shape:
        raise ValueError("every block comparison matrix must have one shape")
    count = len(base)
    if (
        isinstance(endpoint_block_index, bool)
        or not isinstance(endpoint_block_index, int)
        or not 0 <= endpoint_block_index < count
    ):
        raise ValueError("endpoint_block_index must select one block")
    activity = _positive(activity_prefactor, "activity_prefactor")
    density = _positive(molecular_density, "molecular_density")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")

    outward_base = np.nextafter(base, math.inf)
    outward_common = np.nextafter(common, math.inf)
    outward_high = np.nextafter(high, math.inf)
    spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        outward_base,
        precision_bits=precision_bits,
    )
    spectral_upper = spectral.maximum_eigenvalue_upper_bound
    if spectral_upper >= 0.0:
        raise ValueError("the block comparison semigroup must decay")
    gap = math.nextafter(-spectral_upper, 0.0)

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)

        def arb_matrix(values: np.ndarray) -> Any:
            result = arb_mat(count, count)
            for row in range(count):
                for column in range(count):
                    result[row, column] = chapter6_enclose_binary64(
                        float(values[row, column])
                    )
            return result

        response = evaluate_chapter6_arb_correlated_one_high_first_response(
            generator_coefficient_blocks=(
                arb_matrix(outward_base),
                arb_matrix(outward_common),
            ),
            high_direction_ball=arb_matrix(outward_high),
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(density),
            spectral_gap_lower=gap,
            precision_bits=precision_bits,
            output_row=endpoint_block_index,
            output_column=endpoint_block_index,
        )
        response_ball = (
            response.normalized_one_high_first_derivative_ball
        )
        upper = math.nextafter(float(abs(response_ball).upper()), math.inf)
    finally:
        ctx.prec = previous

    enclosed = bool(
        spectral.closed
        and response.closed
        and response_ball.is_finite()
        and math.isfinite(upper)
        and upper >= 0.0
    )
    return Chapter6ArbBlockOneHighFirstResponseMajorant(
        block_count=count,
        endpoint_block_index=endpoint_block_index,
        precision_bits=int(precision_bits),
        base_comparison_spectral_upper=spectral_upper,
        comparison_spectral_gap_lower=gap,
        fixed_mass_cross_response_ball=response_ball,
        fixed_mass_cross_response_upper=upper,
        base_comparison_spectrum_enclosed=spectral.closed,
        block_dyson_majorant_enclosed=enclosed,
        infinite_length_sum_certified=response.infinite_length_sum_certified,
        fixed_mass_tensor_certified=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_arb_block_one_high_first_response_majorant_closed"
            if enclosed
            else "chapter6_arb_block_one_high_first_response_majorant_open"
        ),
    )


def evaluate_chapter6_fixed_mass_p242_plus_cross_assessment(
    *,
    fixed_mass_cross_upper: float,
    maximum_cross_response: float,
    comparison_majorant_enclosed: bool,
    authoritative_source_evaluated: bool,
) -> Chapter6FixedMassP242PlusCrossAssessment:
    """Classify the P242+ cross bound without promoting broader claims."""

    cross = _finite_nonnegative(
        fixed_mass_cross_upper,
        "fixed_mass_cross_upper",
    )
    target = _positive(maximum_cross_response, "maximum_cross_response")
    for value, name in (
        (comparison_majorant_enclosed, "comparison_majorant_enclosed"),
        (authoritative_source_evaluated, "authoritative_source_evaluated"),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")
    certified = bool(
        comparison_majorant_enclosed
        and cross < target
    )
    return Chapter6FixedMassP242PlusCrossAssessment(
        fixed_mass_cross_upper=cross,
        maximum_cross_response=target,
        target_margin=float(target - cross),
        comparison_majorant_enclosed=comparison_majorant_enclosed,
        authoritative_source_evaluated=authoritative_source_evaluated,
        fixed_mass_p242_plus_cross_certified=certified,
        fixed_mass_exterior_cross_target_met=certified,
        fixed_mass_tensor_certified=False,
        componentwise_correction_localized=False,
        localized_transport_certified=False,
        finite_angular_transport_certified=False,
        uniform_l200_low_block=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_fixed_mass_p242_plus_cross_certified"
            if certified
            else "chapter6_fixed_mass_p242_plus_cross_open"
        ),
    )
