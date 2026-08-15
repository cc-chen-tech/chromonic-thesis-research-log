#!/usr/bin/env python3
"""Pilot the Chapter 5 one-high cubic and two-high quartic source bounds."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

try:
    from scripts.chapter5_continuum_checkpoint_bundle import (
        BUNDLE_DIRECTORY,
        REQUIRED_ARTIFACT_FILENAMES,
        load_chapter5_continuum_checkpoint_bundle,
    )
    from scripts import check_chapter5_wlc_source_sobolev as source_checker
    from scripts import check_chapter5_wlc_arb_low_ball_tube as low_ball_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import (
        run_chapter5_wlc_low_hessian_directions_l400 as low_hessian_runner,
    )
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        _load_source_cache,
        _source_signature,
        load_chapter5_wlc_quartic_runner_state,
    )
    from scripts.check_chapter5_wlc_arb_local_root import (
        BASELINE_L10_LOG_PERSISTENCE_TANGENT,
    )
except ModuleNotFoundError:
    from chapter5_continuum_checkpoint_bundle import (  # type: ignore[no-redef]
        BUNDLE_DIRECTORY,
        REQUIRED_ARTIFACT_FILENAMES,
        load_chapter5_continuum_checkpoint_bundle,
    )
    import check_chapter5_wlc_source_sobolev as source_checker
    import check_chapter5_wlc_arb_low_ball_tube as low_ball_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import run_chapter5_wlc_low_hessian_directions_l400 as low_hessian_runner
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    from run_chapter5_wlc_quartic_directions_l400 import (
        _load_source_cache,
        _source_signature,
        load_chapter5_wlc_quartic_runner_state,
    )
    from check_chapter5_wlc_arb_local_root import (  # type: ignore[no-redef]
        BASELINE_L10_LOG_PERSISTENCE_TANGENT,
    )


DEFAULT_SOURCE_CACHE = (
    BUNDLE_DIRECTORY / REQUIRED_ARTIFACT_FILENAMES["source_l400"]
)
DEFAULT_LOW_HESSIAN_CHECKPOINT = (
    BUNDLE_DIRECTORY / REQUIRED_ARTIFACT_FILENAMES["low_hessian_l400"]
)
DEFAULT_DENSITY_TUBE_LOW_HESSIAN_CHECKPOINT = (
    BUNDLE_DIRECTORY
    / REQUIRED_ARTIFACT_FILENAMES["low_hessian_density_tube_l400"]
)

import numpy as np
from chromonic.chapter5_wlc import (
    even_legendre_gaunt_slice,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseRoot,
    evaluate_chapter5_wlc_infinite_phase_residual,
    evaluate_chapter5_wlc_spectral_population,
)
from chromonic.chapter5_wlc_high_tail_targets import (
    evaluate_chapter5_wlc_high_tail_targets,
)
from chromonic.chapter5_wlc_high_block_trace import (
    certify_chapter5_wlc_high_block_trace,
)
from chromonic.chapter5_wlc_high_multiplier_gradient import (
    Chapter5WLCHighMultiplierGradientTrace,
    certify_chapter5_wlc_high_multiplier_gradient_trace,
)
from chromonic.chapter5_wlc_arb_affine_thermodynamic_predictor import (
    _selected_gaunt_matrix,
    evaluate_chapter5_wlc_arb_affine_source_predictor,
)
from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_affine_semigroup,
    certify_chapter5_wlc_h4_affine_semigroup_field_tail,
)
from chromonic.chapter5_wlc_low_hessian_reconstruction import (
    bound_chapter5_wlc_symmetric_hessian_spectral_norm,
    reconstruct_chapter5_wlc_symmetric_hessian_intervals,
)
from chromonic.chapter5_wlc_persistence_source_transfer import (
    certify_chapter5_wlc_correlated_persistence_low_response_transfer,
    certify_chapter5_wlc_persistence_low_response_transfer,
    certify_chapter5_wlc_persistence_nonlinear_tensor_transfer,
    certify_chapter5_wlc_persistence_source_predictor_budget,
    certify_chapter5_wlc_persistence_source_rectangle,
)
from chromonic.chapter5_wlc_persistence_semigroup_derivative import (
    certify_chapter5_wlc_affine_persistence_l2_derivative,
)
from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_high_cell,
    evaluate_chapter6_arb_p2468_correlated_two_high_cell,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
    evaluate_chapter6_arb_symmetric_cubic_tensor_nd,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_quadratic_tensor,
    evaluate_chapter6_arb_correlated_two_high_second_jet,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_quadratic_tensor,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_tensor,
    evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor,
)
from chromonic.chapter6_wlc_source_sobolev import (
    evaluate_chapter6_wlc_gradient_envelope,
    evaluate_chapter6_wlc_sobolev_source_tail,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


CHAPTER5_HIGH_CUBIC_MINIMUM_DEGREE = 10
CHAPTER5_HIGH_CUBIC_MAXIMUM_ANGULAR_DEGREE = 60
CHAPTER5_HIGH_CUBIC_PRECISION_BITS = 128
CHAPTER5_HIGH_CUBIC_LENGTH_PREFIX = 200
CHAPTER5_HIGH_CUBIC_LOW_RADIUS = 0.00135
CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS = 0.0017
CHAPTER5_HIGH_CUBIC_ALLOWABLE_C3 = 76.0
CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_ONE_HIGH = 2701.0
CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_TWO_HIGH = 2701.0
CHAPTER5_HIGH_RESPONSE_ALLOWABLE = 0.1
CHAPTER5_SOURCE_LOW_RADIUS = 0.001195
CHAPTER5_SOURCE_HIGH_RADIUS = 0.001695
CHAPTER5_SOURCE_BARTA_GRID_POINTS = 5001
CHAPTER5_SOURCE_SMOOTHING_TIME = 0.6
CHAPTER5_HIGH_CUBIC_LOW_CUBE = (
    (
        -CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
        CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
    ),
) * 4


@dataclass(frozen=True)
class Chapter5WLCHighCubicPilotRow:
    source_maximum_degree: int
    source_root_residual: float
    source_field_tail_linf_upper: float
    maximum_angular_degree: int
    high_degrees: tuple[int, ...]
    high_generator_square_sum_upper: float
    high_base_radius: float
    fixed_slot_one_high_cubic_upper: float
    one_high_cubic_projection_tail_upper: float
    embedded_one_high_cubic_upper: float
    complete_one_high_cubic_sector_upper: float
    fixed_slot_one_high_quartic_upper: float
    one_high_quartic_projection_tail_upper: float
    complete_one_high_quartic_sector_upper: float
    fixed_slot_two_high_quartic_upper: float
    two_high_quartic_projection_tail_upper: float
    complete_two_high_quartic_sector_upper: float
    explicit_high_diagonal_trace_upper: float
    projection_tail_high_trace_upper: float
    complete_high_response_on_ball_upper: float
    source_tail_residual_upper: float
    source_low_residual_upper: float
    source_high_residual_upper: float
    source_low_radius: float
    source_high_radius: float
    low_cubic_response_upper: float
    low_quartic_response_upper: float
    source_total_variation_upper: float
    source_low_invariance_slack_lower: float
    source_high_invariance_slack_lower: float
    source_weighted_contraction_upper: float
    allowable_one_high_cubic_upper: float
    allowable_one_high_quartic_upper: float
    allowable_two_high_quartic_upper: float
    allowable_high_response_on_ball_upper: float
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    p2468_center_cell_enclosed: bool
    normalized_high_hull_enclosed: bool
    high_base_ball_enclosed: bool
    one_high_cubic_finite_projection_enclosed: bool
    one_high_quartic_finite_projection_enclosed: bool
    two_high_quartic_finite_projection_enclosed: bool
    one_high_cubic_projection_tail_enclosed: bool
    one_high_quartic_projection_tail_enclosed: bool
    two_high_quartic_projection_tail_enclosed: bool
    angular_projection_tail_enclosed: bool
    full_low_ball_enclosed: bool
    high_response_projection_tail_enclosed: bool
    high_block_on_ball_enclosed: bool
    source_radii_closed: bool
    continuum_source_enclosed: bool
    source_completion: object
    status: str


@dataclass(frozen=True)
class Chapter5WLCSourceRectangleComparisonEvidence:
    """Shared S24 source rectangle and its three-shell comparison."""

    source_signature: str
    source: object
    source_basis: object
    context: object
    source_cross_root: object
    source_tail_linf_upper: float
    high_degrees: tuple[int, ...]
    high_hull: object
    high_tail_targets: object
    high_base_entrywise_radius: np.ndarray
    high_base_norm_uncertainty: float
    correlated_cell: object
    base_comparison_matrix: np.ndarray
    activity_prefactor: float
    molecular_density: float
    target_density_radius: float
    log_persistence_half_width: float
    target_density_interval: tuple[float, float]
    source_low_radius: float
    source_high_radius: float
    source_cross_enclosed: bool
    source_support_exhausted: bool

    @property
    def closed(self) -> bool:
        return bool(
            len(self.source_signature) == 64
            and self.high_hull.closed
            and self.high_tail_targets.closed
            and self.correlated_cell.closed
            and self.base_comparison_matrix.shape == (3, 3)
            and np.array_equal(
                self.base_comparison_matrix,
                self.base_comparison_matrix.T,
            )
            and self.activity_prefactor > 0.0
            and self.molecular_density > 0.0
            and self.target_density_radius >= 0.0
            and self.log_persistence_half_width >= 0.0
            and self.target_density_interval[0] > 0.0
            and self.target_density_interval[0]
            <= self.molecular_density
            <= self.target_density_interval[1]
            and self.source_low_radius > 0.0
            and self.source_high_radius > 0.0
            and self.source_cross_enclosed
            and self.source_support_exhausted
        )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


@lru_cache(maxsize=1)
def _chapter5_l400_projected_context():
    """Load the authoritative L400 source and retain its exact L60 block."""

    load_chapter5_continuum_checkpoint_bundle()
    source = _load_source_cache(Path(DEFAULT_SOURCE_CACHE))
    dimension = CHAPTER5_HIGH_CUBIC_MAXIMUM_ANGULAR_DEGREE // 2 + 1
    generator = np.asarray(
        source.generator[:dimension, :dimension],
        dtype=float,
    )
    gaunts = tuple(
        np.asarray(matrix[:dimension, :dimension], dtype=float)
        for matrix in source.gaunt_top4
    )
    weights = tuple(float(value) for value in source.interaction_weights)
    frame = box_checker.chapter6_p2468_anchored_fourth_frame()
    center_jets = tuple(
        box_checker.evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
            direction_coordinates=direction,
            lambda_effective=source.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=source.molecular_density,
            spectral_gap_lower=source.spectral_gap_lower,
            length_cutoff=1,
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
        )
        for direction in frame.directions
    )
    taylor = box_checker.evaluate_chapter6_arb_multiplier_taylor_nd(
        center_jets,
        frame,
    )
    linear = taylor.homogeneous_polynomials[0]
    slopes = tuple(
        float(
            linear.coefficient_balls[
                tuple(int(index == axis) for index in range(4))
            ].mid()
        )
        for axis in range(4)
    )
    context = box_checker.Chapter6WLCArbP2468AuthoritativeContext(
        generator=generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        activity_prefactor=1.0,
        target_molecular_density=source.molecular_density,
        physical_energy_radius=CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
        reference_spectral_gap=source.spectral_gap_lower,
        source_lambda=source.lambda_effective,
        root_max_abs_residual=source.root_max_abs_residual,
        frame=frame,
        center_directional_jets=center_jets,
        multiplier_taylor=taylor,
        affine_multiplier_slopes=slopes,
        mixed_fourth_tensor_target=math.inf,
        quadratic_tensor_ceiling=math.inf,
    )
    basis = even_legendre_wlc_basis(
        CHAPTER5_HIGH_CUBIC_MAXIMUM_ANGULAR_DEGREE,
        512,
    )
    source_field_coefficients = -np.asarray(
        source.generator[0, 1:],
        dtype=float,
    )
    source_degrees = np.arange(
        2,
        2 * len(source_field_coefficients) + 1,
        2,
        dtype=int,
    )
    source_tail_linf = math.nextafter(
        float(
            np.sum(
                np.abs(source_field_coefficients[30:])
                * np.sqrt(2.0 * source_degrees[30:] + 1.0)
            )
        ),
        math.inf,
    )
    truncated_field = source_field_coefficients[:30]
    fake_state = SimpleNamespace(
        field_coefficients=truncated_field,
        basis=SimpleNamespace(
            degrees=np.arange(
                0,
                CHAPTER5_HIGH_CUBIC_MAXIMUM_ANGULAR_DEGREE + 1,
                2,
                dtype=int,
            )
        ),
        propagator=SimpleNamespace(persistence_length=10.0),
    )
    fake_root = SimpleNamespace(
        result=SimpleNamespace(
            state=fake_state,
            lambda_effective=source.lambda_effective,
        )
    )
    return source, basis, context, fake_root, source_tail_linf


def _chapter5_persistence_generator_entrywise_radii(
    *,
    dimension: int,
    persistence_length: float,
    log_persistence_half_width: float,
) -> np.ndarray:
    """Return the exact diagonal diffusion displacement on ``|log lp|<=h``."""

    if isinstance(dimension, bool) or int(dimension) != dimension or dimension <= 0:
        raise ValueError("dimension must be a positive integer")
    persistence = float(persistence_length)
    half_width = float(log_persistence_half_width)
    if not math.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be positive")
    if not math.isfinite(half_width) or half_width < 0.0:
        raise ValueError("log_persistence_half_width must be nonnegative")
    result = np.zeros((int(dimension), int(dimension)), dtype=float)
    relative = math.expm1(half_width)
    for index in range(int(dimension)):
        degree = 2 * index
        result[index, index] = math.nextafter(
            degree * (degree + 1) / (2.0 * persistence) * relative,
            math.inf,
        ) if degree else 0.0
    return result


def _chapter5_log_persistence_generator_direction(
    *,
    dimension: int,
    persistence_length: float,
    gaunt_matrices: object,
    field_log_persistence_tangent: object,
) -> np.ndarray:
    """Return the single physical generator tangent at the baseline source."""

    if isinstance(dimension, bool) or int(dimension) != dimension or dimension <= 0:
        raise ValueError("dimension must be a positive integer")
    persistence = float(persistence_length)
    if not math.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be positive")
    gaunts = tuple(np.asarray(matrix, dtype=float) for matrix in gaunt_matrices)
    tangent = np.asarray(field_log_persistence_tangent, dtype=float)
    size = int(dimension)
    if len(gaunts) != tangent.size:
        raise ValueError("field tangent and Gaunt matrices must have one length")
    if tangent.ndim != 1 or np.any(~np.isfinite(tangent)):
        raise ValueError("field_log_persistence_tangent must be finite")
    if any(
        matrix.shape != (size, size) or np.any(~np.isfinite(matrix))
        for matrix in gaunts
    ):
        raise ValueError("every Gaunt matrix must match the generator dimension")

    result = np.zeros((size, size), dtype=float)
    for index in range(size):
        degree = 2 * index
        result[index, index] = degree * (degree + 1) / (2.0 * persistence)
    for coefficient, gaunt in zip(tangent, gaunts):
        result -= coefficient * gaunt
    return np.asarray(0.5 * (result + result.T), dtype=float)


def _chapter5_arb_log_persistence_generator_direction(
    *,
    maximum_degree: int,
    persistence_length: float,
    field_log_persistence_tangent: object,
    precision_bits: int,
):
    """Enclose the physical log-persistence tangent as one Arb matrix."""

    if (
        isinstance(maximum_degree, bool)
        or not isinstance(maximum_degree, int)
        or maximum_degree < 0
        or maximum_degree % 2
    ):
        raise ValueError("maximum_degree must be a nonnegative even integer")
    persistence = float(persistence_length)
    if not math.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be positive")
    tangent = np.asarray(field_log_persistence_tangent, dtype=float)
    if tangent.ndim != 1 or np.any(~np.isfinite(tangent)):
        raise ValueError("field_log_persistence_tangent must be finite")
    if 2 * tangent.size > maximum_degree:
        raise ValueError("field tangent exceeds the retained angular degree")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        dimension = maximum_degree // 2 + 1
        direction = arb_mat(dimension, dimension)
        persistence_ball = chapter6_enclose_binary64(persistence)
        for index in range(dimension):
            degree = 2 * index
            direction[index, index] = arb(degree * (degree + 1)) / (
                2 * persistence_ball
            )
        for index, coefficient in enumerate(tangent):
            gaunt = _selected_gaunt_matrix(
                insertion_degree=2 * (index + 1),
                maximum_degree=maximum_degree,
                arb=arb,
                arb_mat=arb_mat,
            )
            direction -= gaunt * chapter6_enclose_binary64(float(coefficient))
        return direction
    finally:
        ctx.prec = previous


@lru_cache(maxsize=8)
def evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
    target_density_radius: float = 0.0,
    log_persistence_half_width: float = 0.0,
) -> Chapter5WLCSourceRectangleComparisonEvidence:
    """Reconstruct the one authoritative S24 source/comparison object."""

    radius = float(target_density_radius)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("target_density_radius must be finite and nonnegative")
    (
        source,
        source_basis,
        context,
        source_cross_root,
        source_tail_linf,
    ) = _chapter5_l400_projected_context()
    if radius >= context.target_molecular_density:
        raise ValueError(
            "target_density_radius must be smaller than the source density"
        )
    persistence_half_width = float(log_persistence_half_width)
    if (
        not math.isfinite(persistence_half_width)
        or persistence_half_width < 0.0
    ):
        raise ValueError(
            "log_persistence_half_width must be finite and nonnegative"
        )
    density_upper = math.nextafter(
        context.target_molecular_density + radius,
        math.inf,
    )
    maximum_degree = CHAPTER5_HIGH_CUBIC_MAXIMUM_ANGULAR_DEGREE
    high_degrees = tuple(
        range(
            CHAPTER5_HIGH_CUBIC_MINIMUM_DEGREE,
            2 * maximum_degree + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        source_basis,
        high_degrees,
    )
    hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
    )
    tail = evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=density_upper,
        minimum_high_degree=CHAPTER5_HIGH_CUBIC_MINIMUM_DEGREE,
        low_variation_coefficient_budget=1.0,
    )
    square_sum = tail.high_generator_square_sum_upper
    high_base_entrywise_radius = np.asarray(
        [
            [
                math.nextafter(
                    CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS
                    * float(
                        abs(
                            hull.normalized_direction_ball[row, column]
                        ).upper()
                    ),
                    math.inf,
                )
                for column in range(
                    hull.normalized_direction_ball.ncols()
                )
            ]
            for row in range(hull.normalized_direction_ball.nrows())
        ],
        dtype=float,
    )
    persistence_radii = _chapter5_persistence_generator_entrywise_radii(
        dimension=high_base_entrywise_radius.shape[0],
        persistence_length=10.0,
        log_persistence_half_width=persistence_half_width,
    )
    high_base_entrywise_radius = np.nextafter(
        high_base_entrywise_radius + persistence_radii,
        np.full_like(high_base_entrywise_radius, math.inf),
    )
    high_base_norm_uncertainty = math.nextafter(
        CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS * math.sqrt(square_sum),
        math.inf,
    )
    cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=CHAPTER5_HIGH_CUBIC_LOW_CUBE,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=0.006,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=CHAPTER5_HIGH_CUBIC_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        common_derivative_order=2,
        generator_entrywise_radius=high_base_entrywise_radius,
        additional_generator_norm_uncertainty=(
            high_base_norm_uncertainty + source_tail_linf
        ),
        target_molecular_density_radius=radius,
    )
    (
        _,
        base_comparison,
        _,
        _,
        _,
        _,
        source_cross_closed,
        source_support_exhausted,
    ) = matched_checker._source_cross_data(
        source_cross_root,
        projected_spectral_gap_lower=cell.spectral_gap_lower,
        generator_displacement_upper=(
            cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=cell.lambda_displacement_upper_bound,
    )
    base = np.asarray(base_comparison, dtype=float).copy()
    base.setflags(write=False)
    radii = np.asarray(high_base_entrywise_radius, dtype=float).copy()
    radii.setflags(write=False)
    return Chapter5WLCSourceRectangleComparisonEvidence(
        source_signature=_source_signature(source),
        source=source,
        source_basis=source_basis,
        context=context,
        source_cross_root=source_cross_root,
        source_tail_linf_upper=source_tail_linf,
        high_degrees=high_degrees,
        high_hull=hull,
        high_tail_targets=tail,
        high_base_entrywise_radius=radii,
        high_base_norm_uncertainty=high_base_norm_uncertainty,
        correlated_cell=cell,
        base_comparison_matrix=base,
        activity_prefactor=context.activity_prefactor,
        molecular_density=context.target_molecular_density,
        target_density_radius=radius,
        log_persistence_half_width=persistence_half_width,
        target_density_interval=(
            math.nextafter(
                context.target_molecular_density - radius,
                -math.inf,
            ),
            density_upper,
        ),
        source_low_radius=CHAPTER5_SOURCE_LOW_RADIUS,
        source_high_radius=CHAPTER5_SOURCE_HIGH_RADIUS,
        source_cross_enclosed=source_cross_closed,
        source_support_exhausted=source_support_exhausted,
    )


def _certified_center_low_response(
    source,
    *,
    target_density_radius: float = 0.0,
) -> tuple[float, bool]:
    """Replay the ten-ray retained-low Hessian evidence for this source."""

    if not math.isfinite(target_density_radius) or target_density_radius < 0.0:
        raise ValueError("target_density_radius must be finite and nonnegative")
    checkpoint = (
        DEFAULT_DENSITY_TUBE_LOW_HESSIAN_CHECKPOINT
        if target_density_radius > 0.0
        else DEFAULT_LOW_HESSIAN_CHECKPOINT
    )
    if checkpoint.parent == BUNDLE_DIRECTORY:
        load_chapter5_continuum_checkpoint_bundle()
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    design = low_hessian_runner.chapter5_wlc_symmetric_hessian_direction_design()
    if target_density_radius > 0.0:
        source_signature = low_hessian_runner._low_hessian_source_signature(
            source,
            target_density_radius=target_density_radius,
        )
    else:
        source_signature = low_hessian_runner._low_hessian_source_signature(
            source
        )
    state = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=checkpoint,
        source_signature=source_signature,
        directions=design.directions,
        runtime_versions=payload.get("runtime_versions"),
        require_complete=True,
    )
    intervals = []
    for result in state.results:
        if result is None:
            raise ValueError("low-Hessian checkpoint is incomplete")
        lower = float(result.lower)
        upper = float(result.upper)
        if not (
            result.jet_closed
            and math.isfinite(lower)
            and math.isfinite(upper)
            and lower <= upper
        ):
            raise ValueError("low-Hessian direction evidence is invalid")
        intervals.append(
            (Fraction.from_float(lower), Fraction.from_float(upper))
        )
    reconstruction = reconstruct_chapter5_wlc_symmetric_hessian_intervals(
        intervals
    )
    spectral = bound_chapter5_wlc_symmetric_hessian_spectral_norm(
        reconstruction.matrix_intervals
    )
    closed = bool(
        reconstruction.closed
        and spectral.closed
        and spectral.strict_contraction
    )
    return float(spectral.operator_norm_upper), closed


@lru_cache(maxsize=None)
def evaluate_chapter5_wlc_high_multiplier_gradient_trace_evidence(
    target_density_radius: float = 0.0,
) -> Chapter5WLCHighMultiplierGradientTrace:
    """Enclose the complete P10+ multiplier gradient on one product tube.

    The already certified two-high Schur jets split the positive direct
    response into its fixed-mass part and the removed multiplier correction.
    For every normalized high direction that correction is

    ``chi * |D_h lambda|^2``.

    Explicit P10--P120 corrections are summed with their interaction weights.
    The marked projection-exterior correction controls every remaining even
    degree at once.  No degree-by-degree extrapolation is used.
    """

    radius = float(target_density_radius)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(
            "target_density_radius must be finite and nonnegative"
        )
    evidence = evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
        radius
    )
    if not evidence.closed:
        raise ValueError("source rectangle comparison evidence must close")
    cell = evidence.correlated_cell
    hull = evidence.high_hull
    context = evidence.context
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER5_HIGH_CUBIC_PRECISION_BITS
        quartic = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=hull.normalized_direction_ball,
            second_high_direction_ball=hull.normalized_direction_ball,
        )
        high_diagonal_jets = tuple(
            evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=(
                    cell.correlated_common_generator_block_families[0]
                ),
                first_high_direction_ball=direction,
                second_high_direction_ball=direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
                certified_mass_susceptibility_ball=(
                    cell.susceptibility_ball
                    / cell.target_molecular_density_ball
                ),
            )
            for direction in hull.normalized_direction_balls
        )
    finally:
        ctx.prec = previous

    common_families = []
    for path in cell.directional_jets:
        multiplier_one = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[1]).upper()),
            math.inf,
        )
        multiplier_two = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[2]).upper()),
            math.inf,
        )
        order_one = np.ones((3, 3), dtype=float)
        order_one[np.diag_indices(3)] += multiplier_one
        order_two = np.eye(3, dtype=float) * multiplier_two
        common_families.append((order_one, order_two))
    projection = (
        evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor(
            base_comparison_matrix=evidence.base_comparison_matrix,
            common_taylor_block_norm_families=tuple(common_families),
            first_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            second_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=context.target_molecular_density,
            projected_jets=quartic.directional_jets,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    correction_uppers = tuple(
        math.nextafter(
            float(
                abs(
                    jet.direct_two_high_series[0]
                    - jet.fixed_mass_two_high_series[0]
                ).upper()
            ),
            math.inf,
        )
        for jet in high_diagonal_jets
    )
    weight_uppers = tuple(
        math.nextafter(
            math.nextafter(
                2.0 * context.target_molecular_density,
                math.inf,
            )
            * math.nextafter(
                (2.0 * degree + 1.0)
                * -chapter6_onsager_even_eigenvalue_closed_form(degree),
                math.inf,
            ),
            math.inf,
        )
        for degree in evidence.high_degrees
    )
    projection_correction = math.nextafter(
        max(
            jet.schur_correction_base_response_upper
            for jet in projection.directional_jets
        ),
        math.inf,
    )
    susceptibility_lower = math.nextafter(
        float(
            (
                cell.susceptibility_ball
                / cell.target_molecular_density_ball
            ).lower()
        ),
        0.0,
    )
    return certify_chapter5_wlc_high_multiplier_gradient_trace(
        high_degrees=evidence.high_degrees,
        normalized_schur_correction_uppers=correction_uppers,
        generator_weight_square_uppers=weight_uppers,
        total_weight_square_sum_upper=(
            evidence.high_tail_targets.high_generator_square_sum_upper
        ),
        projection_tail_normalized_correction_upper=projection_correction,
        mass_susceptibility_lower=susceptibility_lower,
        every_explicit_correction_enclosed=bool(
            len(high_diagonal_jets) == len(evidence.high_degrees)
            and all(jet.closed for jet in high_diagonal_jets)
        ),
        total_weight_tail_enclosed=evidence.high_tail_targets.closed,
        projection_tail_enclosed=projection.closed,
    )


@lru_cache(maxsize=4)
def evaluate_chapter5_wlc_persistence_high_response_trace_evidence(
    *,
    target_density_radius: float,
    log_persistence_half_width: float,
):
    """Enclose the complete P10+ response on a structured persistence box."""

    radius = float(target_density_radius)
    half_width = float(log_persistence_half_width)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("target_density_radius must be finite and nonnegative")
    if not math.isfinite(half_width) or half_width < 0.0:
        raise ValueError(
            "log_persistence_half_width must be finite and nonnegative"
        )
    evidence = evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
        radius,
        half_width,
    )
    if not evidence.closed:
        raise ValueError("persistence source comparison evidence must close")
    cell = evidence.correlated_cell
    hull = evidence.high_hull
    context = evidence.context
    _, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER5_HIGH_CUBIC_PRECISION_BITS
        quartic = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=hull.normalized_direction_ball,
            second_high_direction_ball=hull.normalized_direction_ball,
        )
        high_diagonal_jets = tuple(
            evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=(
                    cell.correlated_common_generator_block_families[0]
                ),
                first_high_direction_ball=direction,
                second_high_direction_ball=direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
                certified_mass_susceptibility_ball=(
                    cell.susceptibility_ball
                    / cell.target_molecular_density_ball
                ),
            )
            for direction in hull.normalized_direction_balls
        )
    finally:
        ctx.prec = previous

    common_families = []
    for path in cell.directional_jets:
        multiplier_one = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[1]).upper()),
            math.inf,
        )
        multiplier_two = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[2]).upper()),
            math.inf,
        )
        order_one = np.ones((3, 3), dtype=float)
        order_one[np.diag_indices(3)] += multiplier_one
        order_two = np.eye(3, dtype=float) * multiplier_two
        common_families.append((order_one, order_two))
    projection = (
        evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor(
            base_comparison_matrix=evidence.base_comparison_matrix,
            common_taylor_block_norm_families=tuple(common_families),
            first_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            second_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=evidence.target_density_interval[1],
            projected_jets=quartic.directional_jets,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    responses = tuple(
        math.nextafter(
            float(abs(jet.fixed_mass_two_high_series[0]).upper()),
            math.inf,
        )
        for jet in high_diagonal_jets
    )
    density_upper = evidence.target_density_interval[1]
    weights = tuple(
        math.nextafter(
            math.nextafter(2.0 * density_upper, math.inf)
            * math.nextafter(
                (2.0 * degree + 1.0)
                * -chapter6_onsager_even_eigenvalue_closed_form(degree),
                math.inf,
            ),
            math.inf,
        )
        for degree in evidence.high_degrees
    )
    projection_response = math.nextafter(
        projection.maximum_base_response_exterior_upper,
        math.inf,
    )
    return certify_chapter5_wlc_high_block_trace(
        high_degrees=evidence.high_degrees,
        normalized_diagonal_response_uppers=responses,
        generator_weight_square_uppers=weights,
        total_weight_square_sum_upper=(
            evidence.high_tail_targets.high_generator_square_sum_upper
        ),
        projection_tail_normalized_response_upper=projection_response,
        every_explicit_diagonal_enclosed=bool(
            len(high_diagonal_jets) == len(evidence.high_degrees)
            and all(jet.closed for jet in high_diagonal_jets)
        ),
        total_weight_tail_enclosed=evidence.high_tail_targets.closed,
        projection_tail_enclosed=projection.closed,
        positive_fixed_mass_response_certified=bool(
            all(
                jet.fixed_mass_schur_complement_enclosed
                and float(jet.mass_susceptibility_ball.lower()) > 0.0
                for jet in high_diagonal_jets
            )
        ),
    )


@lru_cache(maxsize=4)
def evaluate_chapter5_wlc_persistence_nonlinear_tensor_evidence(
    *,
    target_density_radius: float,
    log_persistence_half_width: float,
):
    """Enclose every nonlinear tensor sector on one persistence box."""

    radius = float(target_density_radius)
    half_width = float(log_persistence_half_width)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("target_density_radius must be finite and nonnegative")
    if not math.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("log_persistence_half_width must be positive")
    evidence = evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
        radius,
        half_width,
    )
    if not evidence.closed:
        raise ValueError("persistence source comparison evidence must close")
    context = evidence.context
    cell = evidence.correlated_cell
    hull = evidence.high_hull
    density_upper = evidence.target_density_interval[1]
    square_sum = evidence.high_tail_targets.high_generator_square_sum_upper
    common_arguments = dict(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=CHAPTER5_HIGH_CUBIC_LOW_CUBE,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=0.006,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=CHAPTER5_HIGH_CUBIC_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        generator_entrywise_radius=evidence.high_base_entrywise_radius,
        additional_generator_norm_uncertainty=(
            evidence.high_base_norm_uncertainty
            + evidence.source_tail_linf_upper
        ),
        target_molecular_density_radius=radius,
    )
    quartic_cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        **common_arguments,
        common_derivative_order=3,
    )
    low_quartic_cell = evaluate_chapter6_arb_p2468_box_cell(
        **common_arguments,
    )

    _, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER5_HIGH_CUBIC_PRECISION_BITS
        one_high_cubic = (
            evaluate_chapter6_arb_correlated_one_high_quadratic_tensor(
                common_generator_block_families=(
                    cell.correlated_common_generator_block_families
                ),
                high_direction_ball=hull.normalized_direction_ball,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                frame=chapter6_p2468_anchored_quadratic_frame(),
                precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
            )
        )
        two_high_quartic = (
            evaluate_chapter6_arb_p2468_correlated_two_high_cell(
                cell,
                first_high_direction_ball=hull.normalized_direction_ball,
                second_high_direction_ball=hull.normalized_direction_ball,
            )
        )
        one_high_quartic = evaluate_chapter6_arb_p2468_correlated_high_cell(
            quartic_cell,
            high_direction_ball=hull.normalized_direction_ball,
        )
        low_cubic_frame = chapter6_p2468_anchored_cubic_frame()
        low_directional = dict(
            zip(context.frame.directions, low_quartic_cell.directional_jets)
        )
        low_cubic = evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
            tuple(
                low_directional[direction].normalized_third_derivative_ball
                for direction in low_cubic_frame.directions
            ),
            frame=low_cubic_frame,
        )
    finally:
        ctx.prec = previous

    common_families = []
    for path in cell.directional_jets:
        multiplier_one = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[1]).upper()),
            math.inf,
        )
        multiplier_two = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[2]).upper()),
            math.inf,
        )
        order_one = np.ones((3, 3), dtype=float)
        order_one[np.diag_indices(3)] += multiplier_one
        order_two = np.eye(3, dtype=float) * multiplier_two
        common_families.append((order_one, order_two))
    tail_one_high_cubic = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_quadratic_tensor(
            base_comparison_matrix=evidence.base_comparison_matrix,
            common_taylor_block_norm_families=tuple(common_families),
            high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=density_upper,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    tail_two_high_quartic = (
        evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor(
            base_comparison_matrix=evidence.base_comparison_matrix,
            common_taylor_block_norm_families=tuple(common_families),
            first_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            second_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=density_upper,
            projected_jets=two_high_quartic.directional_jets,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    (
        _,
        quartic_base_comparison,
        _,
        _,
        _,
        _,
        quartic_source_cross_closed,
        quartic_source_support_exhausted,
    ) = matched_checker._source_cross_data(
        evidence.source_cross_root,
        projected_spectral_gap_lower=quartic_cell.spectral_gap_lower,
        generator_displacement_upper=(
            quartic_cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=quartic_cell.lambda_displacement_upper_bound,
    )
    quartic_common_families = []
    for path in quartic_cell.directional_jets:
        multipliers = tuple(
            math.nextafter(float(abs(value).upper()), math.inf)
            for value in path.multiplier_coefficient_balls[1:4]
        )
        order_one = np.ones((3, 3), dtype=float)
        order_one[np.diag_indices(3)] += multipliers[0]
        quartic_common_families.append(
            (
                order_one,
                np.eye(3, dtype=float) * multipliers[1],
                np.eye(3, dtype=float) * multipliers[2],
            )
        )
    tail_one_high_quartic = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_tensor(
            base_comparison_matrix=quartic_base_comparison,
            common_taylor_block_norm_families=tuple(
                quartic_common_families
            ),
            high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=density_upper,
            frame=chapter6_p2468_anchored_cubic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )

    total_one_high_cubic = math.nextafter(
        one_high_cubic.tensor.frobenius_norm_upper_bound
        + tail_one_high_cubic.fixed_slot_quadratic_frobenius_upper,
        math.inf,
    )
    one_high_cubic_sector = math.nextafter(
        math.sqrt(3.0) * total_one_high_cubic * math.sqrt(square_sum),
        math.inf,
    )
    total_one_high_quartic = math.nextafter(
        one_high_quartic.tensor.frobenius_norm_upper_bound
        + tail_one_high_quartic.fixed_slot_cubic_frobenius_upper,
        math.inf,
    )
    one_high_quartic_sector = math.nextafter(
        2.0 * total_one_high_quartic * math.sqrt(square_sum),
        math.inf,
    )
    total_two_high_quartic = math.nextafter(
        two_high_quartic.fixed_slot_low_pair_frobenius_upper
        + tail_two_high_quartic.fixed_slot_quadratic_frobenius_upper,
        math.inf,
    )
    two_high_quartic_sector = math.nextafter(
        math.sqrt(6.0) * total_two_high_quartic * square_sum,
        math.inf,
    )
    return certify_chapter5_wlc_persistence_nonlinear_tensor_transfer(
        log_persistence_half_width=half_width,
        low_cubic_response_upper=low_cubic.frobenius_norm_upper_bound,
        low_quartic_response_upper=low_quartic_cell.total_frobenius_upper,
        one_high_cubic_response_upper=one_high_cubic_sector,
        one_high_quartic_response_upper=one_high_quartic_sector,
        two_high_quartic_response_upper=two_high_quartic_sector,
        low_cubic_enclosed=bool(
            low_quartic_cell.closed and low_cubic.closed
        ),
        low_quartic_enclosed=low_quartic_cell.closed,
        one_high_cubic_enclosed=bool(
            cell.closed
            and one_high_cubic.closed
            and evidence.source_cross_enclosed
            and evidence.source_support_exhausted
            and tail_one_high_cubic.closed
        ),
        one_high_quartic_enclosed=bool(
            quartic_cell.closed
            and one_high_quartic.closed
            and quartic_source_cross_closed
            and quartic_source_support_exhausted
            and tail_one_high_quartic.closed
        ),
        two_high_quartic_enclosed=bool(
            cell.closed
            and two_high_quartic.closed
            and evidence.source_cross_enclosed
            and evidence.source_support_exhausted
            and tail_two_high_quartic.closed
        ),
    )


def _evaluate_chapter5_wlc_correlated_persistence_low_response(
    *,
    context: object,
    source_tail_linf_upper: float,
    target_density_radius: float,
    log_persistence_half_width: float,
    field_log_persistence_tangent: object,
    baseline_center_low_response_upper: float,
    base_uniform_low_response_upper: float,
    required_response_variation_upper: float,
):
    """Transport the low Hessian along one physical persistence tangent."""

    half_width = float(log_persistence_half_width)
    persistence_radii = _chapter5_persistence_generator_entrywise_radii(
        dimension=context.generator.shape[0],
        persistence_length=10.0,
        log_persistence_half_width=half_width,
    )
    common_arguments = dict(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=((-1e-12, 1e-12),) * 4,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=0.006,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=CHAPTER5_HIGH_CUBIC_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        common_derivative_order=2,
        additional_generator_norm_uncertainty=source_tail_linf_upper,
        target_molecular_density_radius=target_density_radius,
    )
    interval_cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        **common_arguments,
        generator_entrywise_radius=persistence_radii,
    )
    high_direction = _chapter5_arb_log_persistence_generator_direction(
        maximum_degree=2 * (context.generator.shape[0] - 1),
        persistence_length=10.0,
        field_log_persistence_tangent=field_log_persistence_tangent,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
    )
    directional = evaluate_chapter6_arb_correlated_one_high_quadratic_tensor(
        common_generator_block_families=(
            interval_cell.correlated_common_generator_block_families
        ),
        high_direction_ball=high_direction,
        activity_ball=interval_cell.activity_ball,
        molecular_density_ball=interval_cell.target_molecular_density_ball,
        spectral_gap_lower=interval_cell.spectral_gap_lower,
        frame=chapter6_p2468_anchored_quadratic_frame(),
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
    )
    if not directional.closed:
        raise ValueError("correlated persistence response must be enclosed")
    return certify_chapter5_wlc_correlated_persistence_low_response_transfer(
        baseline_center_low_response_upper=(
            baseline_center_low_response_upper
        ),
        base_uniform_low_response_upper=base_uniform_low_response_upper,
        base_response_cell_enclosed=True,
        log_persistence_half_width=half_width,
        directional_response_frobenius_upper=(
            directional.tensor.frobenius_norm_upper_bound
        ),
        required_response_variation_upper=(
            required_response_variation_upper
        ),
    )


@lru_cache(maxsize=2)
def evaluate_chapter5_wlc_persistence_source_rectangle_evidence(
    *,
    target_density_radius: float,
    log_persistence_half_width: float,
):
    """Certify one nonzero persistence interval of stationary sources."""

    radius = float(target_density_radius)
    half_width = float(log_persistence_half_width)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("target_density_radius must be finite and nonnegative")
    if not math.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("log_persistence_half_width must be positive")

    evidence = evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
        radius,
        half_width,
    )
    if not evidence.closed:
        raise ValueError("persistence source comparison evidence must close")
    source = evidence.source
    context = evidence.context
    center_completion = _evaluate_full_row().source_completion
    center_radii = center_completion.radii_certificate

    source_field = -np.asarray(source.generator[0, 1:], dtype=float)
    tangent = np.zeros_like(source_field)
    baseline_tangent = np.asarray(
        BASELINE_L10_LOG_PERSISTENCE_TANGENT,
        dtype=float,
    )
    tangent[:10] = baseline_tangent[2:12]
    remainder_radii = np.zeros_like(source_field)
    remainder_radii[:10] = 1e-6
    represented_predictor = evaluate_chapter5_wlc_arb_affine_source_predictor(
        field_coefficients=source_field,
        field_log_persistence_tangent=tangent,
        nematic_density=source.molecular_density,
        nematic_density_log_persistence_tangent=float(baseline_tangent[1]),
        lambda_effective=source.lambda_effective,
        lambda_log_persistence_tangent=float(baseline_tangent[-1]),
        persistence_length=10.0,
        log_persistence_half_width=half_width,
        maximum_degree=400,
        retained_field_maximum_degree=20,
        low_maximum_degree=8,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        lambda_remainder_radius=1e-6,
    )
    affine_semigroup_base = certify_chapter5_wlc_h4_affine_semigroup(
        field_coefficients=source_field[:10],
        field_log_persistence_tangent=tangent[:10],
        field_remainder_radii=remainder_radii[:10],
        persistence_length=10.0,
        lambda_effective=source.lambda_effective,
        lambda_log_persistence_tangent=float(baseline_tangent[-1]),
        log_persistence_half_width=half_width,
        lambda_remainder_radius=1e-6,
        required_semigroup_h4_prefactor_upper=1e6,
        ritz_maximum_degree=20,
        spectral_component_count=3,
        exact_generator_maximum_degree=100,
        summation_terminal_degree=120,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
    )
    affine_semigroup = certify_chapter5_wlc_h4_affine_semigroup_field_tail(
        affine_semigroup=affine_semigroup_base,
        first_tail_degree=22,
        tail_field_coefficients=source_field[10:],
    )
    remote_derivative = (
        certify_chapter5_wlc_affine_persistence_l2_derivative(
            affine_semigroup=affine_semigroup_base,
            fixed_field_tail=affine_semigroup,
            field_log_persistence_tangent=tangent[:10],
            lambda_log_persistence_tangent=float(baseline_tangent[-1]),
            molecular_density=source.molecular_density,
            nematic_density_log_persistence_tangent=float(
                baseline_tangent[1]
            ),
            density_remainder_radius=1e-6,
            represented_maximum_degree=400,
            angular_excluded_scale=1.0,
            activity_prefactor=1.0,
            required_remote_energy_derivative_upper=12.0,
        )
    )
    predictor_budget = certify_chapter5_wlc_persistence_source_predictor_budget(
        source_completion=center_completion,
        represented_source_predictor=represented_predictor,
        remote_derivative=remote_derivative,
    )

    baseline_low_response, baseline_low_closed = (
        _certified_center_low_response(source)
    )
    if not baseline_low_closed:
        raise ValueError("baseline low response must be certified")
    density_tube_low_response, density_tube_low_closed = (
        _certified_center_low_response(
            source,
            target_density_radius=radius,
        )
    )
    if not density_tube_low_closed:
        raise ValueError("density-tube low response must be certified")
    low_response = _evaluate_chapter5_wlc_correlated_persistence_low_response(
        context=context,
        source_tail_linf_upper=evidence.source_tail_linf_upper,
        target_density_radius=radius,
        log_persistence_half_width=half_width,
        field_log_persistence_tangent=tangent[:10],
        baseline_center_low_response_upper=baseline_low_response,
        base_uniform_low_response_upper=density_tube_low_response,
        required_response_variation_upper=0.01,
    )
    high_response = evaluate_chapter5_wlc_persistence_high_response_trace_evidence(
        target_density_radius=radius,
        log_persistence_half_width=half_width,
    )
    nonlinear = evaluate_chapter5_wlc_persistence_nonlinear_tensor_evidence(
        target_density_radius=radius,
        log_persistence_half_width=half_width,
    )
    low_residual = math.nextafter(
        math.fsum(
            (
                center_radii.low_residual_bound,
                represented_predictor.low_source_predictor_charge_upper,
            )
        ),
        math.inf,
    )
    high_residual = math.nextafter(
        math.fsum(
            (
                center_radii.high_residual_bound,
                represented_predictor.complete_high_source_predictor_charge_upper,
                remote_derivative.uniform_remote_energy_derivative_upper
                * half_width,
            )
        ),
        math.inf,
    )
    uniform_completion = certify_chapter5_wlc_source_completion(
        center_low_response_bound=low_response.uniform_low_response_upper,
        high_response_on_ball=high_response.complete_high_response_upper,
        low_residual_bound=low_residual,
        high_residual_bound=high_residual,
        low_radius=center_completion.low_radius,
        high_radius=center_completion.high_radius,
        certified_working_radius=center_radii.certified_working_radius,
        low_cubic_response_bound=nonlinear.low_cubic_response_upper,
        high_cubic_response_bound=nonlinear.one_high_cubic_response_upper,
        low_quartic_response_bound=nonlinear.low_quartic_response_upper,
        one_high_quartic_response_bound=(
            nonlinear.one_high_quartic_response_upper
        ),
        two_high_quartic_response_bound=(
            nonlinear.two_high_quartic_response_upper
        ),
        center_low_block_certified=low_response.closed,
        high_block_certified=high_response.closed,
        residual_certified=bool(
            predictor_budget.closed
            and represented_predictor.closed
            and remote_derivative.closed
        ),
        low_cubic_certified=nonlinear.low_cubic_enclosed,
        high_cubic_certified=nonlinear.one_high_cubic_enclosed,
        low_quartic_certified=nonlinear.low_quartic_enclosed,
        one_high_quartic_certified=nonlinear.one_high_quartic_enclosed,
        two_high_quartic_certified=nonlinear.two_high_quartic_enclosed,
        positive_block_structure_certified=bool(
            low_response.closed
            and high_response.positive_fixed_mass_response_certified
        ),
        tensor_domain_low_radius=CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
        tensor_domain_high_radius=CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS,
        variation_low_radius=CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
        variation_high_radius=CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS,
    )
    return certify_chapter5_wlc_persistence_source_rectangle(
        baseline_persistence_length=10.0,
        source_completion=uniform_completion,
        predictor_budget=predictor_budget,
        low_response_transfer=low_response,
        high_response_transfer=high_response,
        nonlinear_tensor_transfer=nonlinear,
    )


def _reconstruct_source_tail(source):
    """Re-evaluate the cached L400 center and its continuum Sobolev tail."""

    maximum_degree = 2 * (int(source.generator.shape[0]) - 1)
    if maximum_degree != 400:
        raise ValueError("continuum source certificate requires L400")
    basis = even_legendre_wlc_basis(
        maximum_degree,
        2 * maximum_degree + 8,
    )
    field = -np.asarray(source.generator[0, 1:], dtype=float)
    provisional = evaluate_chapter5_wlc_infinite_phase_residual(
        basis=basis,
        molecular_density=source.molecular_density,
        field_coefficients=field,
        lambda_effective=source.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(
        np.asarray(source.generator, dtype=float)
    )
    propagator = replace(
        provisional.state.propagator,
        generator=np.asarray(source.generator, dtype=float).copy(),
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        dominant_eigenvalue=float(eigenvalues[-1]),
    )
    population = evaluate_chapter5_wlc_spectral_population(
        propagator=propagator,
        lambda_effective=source.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    modes = population.total_segment_odf_coefficients
    field_residuals = (
        field
        - 2.0
        * source.molecular_density
        * basis.onsager_eigenvalues[1:]
        * modes[1:]
    )
    relative_mass = float(
        (population.molecular_density - source.molecular_density)
        / source.molecular_density
    )
    residual_vector = np.concatenate([field_residuals, [relative_mass]])
    maximum_residual = math.nextafter(
        max(
            float(np.max(np.abs(residual_vector))),
            float(source.root_max_abs_residual),
        ),
        math.inf,
    )
    excluded_free_energy = float(
        source.molecular_density**2
        * np.dot(basis.onsager_eigenvalues, modes**2)
    )
    state = replace(
        provisional.state,
        propagator=propagator,
        spectral_population=population,
        molecular_density=population.molecular_density,
        aggregate_density=population.aggregate_density,
        mean_length=(
            population.molecular_density / population.aggregate_density
        ),
        second_length_moment=population.second_length_moment,
        total_segment_odf_coefficients=modes,
        field_coefficients=field.copy(),
        total_order_parameter=float(modes[1] / math.sqrt(5.0)),
        excluded_free_energy_density=excluded_free_energy,
        free_energy_density=float(
            -provisional.physical_lambda * population.molecular_density
            - population.aggregate_density
            - excluded_free_energy
        ),
        osmotic_pressure=float(
            population.aggregate_density + excluded_free_energy
        ),
    )
    residual = replace(
        provisional,
        state=state,
        field_residuals=field_residuals,
        relative_mass_residual=relative_mass,
        residual_vector=residual_vector,
        max_abs_residual=maximum_residual,
    )
    root = Chapter5WLCInfinitePhaseRoot(
        result=residual,
        residual_norm_history=(maximum_residual,),
        step_norm_history=(),
        iterations=0,
        converged=maximum_residual < 1e-8,
        status=(
            "wlc_infinite_phase_converged"
            if maximum_residual < 1e-8
            else "wlc_infinite_phase_not_converged"
        ),
    )
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=1.0,
        barta_grid_points=CHAPTER5_SOURCE_BARTA_GRID_POINTS,
    )
    envelope = evaluate_chapter6_wlc_gradient_envelope(
        root,
        occupation,
        smoothing_time=CHAPTER5_SOURCE_SMOOTHING_TIME,
    )
    tail = evaluate_chapter6_wlc_sobolev_source_tail(
        envelope,
        maximum_degree=maximum_degree,
        angular_excluded_scale=1.0,
    )
    return root, tail


@lru_cache(maxsize=1)
def _evaluate_full_row() -> Chapter5WLCHighCubicPilotRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    evidence = evaluate_chapter5_wlc_source_rectangle_comparison_evidence()
    if not evidence.closed:
        raise ValueError("shared S24 source/comparison evidence must close")
    maximum_degree = CHAPTER5_HIGH_CUBIC_MAXIMUM_ANGULAR_DEGREE
    source = evidence.source
    source_cross_root = evidence.source_cross_root
    source_tail_linf = evidence.source_tail_linf_upper
    context = evidence.context
    high_degrees = evidence.high_degrees
    hull = evidence.high_hull
    tail = evidence.high_tail_targets
    square_sum = tail.high_generator_square_sum_upper
    high_base_entrywise_radius = evidence.high_base_entrywise_radius
    high_base_norm_uncertainty = evidence.high_base_norm_uncertainty
    cell = evidence.correlated_cell
    quartic_cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=CHAPTER5_HIGH_CUBIC_LOW_CUBE,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=0.006,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=CHAPTER5_HIGH_CUBIC_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        common_derivative_order=3,
        generator_entrywise_radius=high_base_entrywise_radius,
        additional_generator_norm_uncertainty=(
            high_base_norm_uncertainty + source_tail_linf
        ),
    )
    _, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER5_HIGH_CUBIC_PRECISION_BITS
        cubic = evaluate_chapter6_arb_correlated_one_high_quadratic_tensor(
            common_generator_block_families=(
                cell.correlated_common_generator_block_families
            ),
            high_direction_ball=hull.normalized_direction_ball,
            activity_ball=cell.activity_ball,
            molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=cell.spectral_gap_lower,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
        quartic = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=hull.normalized_direction_ball,
            second_high_direction_ball=hull.normalized_direction_ball,
        )
        high_diagonal_jets = tuple(
            evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=(
                    cell.correlated_common_generator_block_families[0]
                ),
                first_high_direction_ball=direction,
                second_high_direction_ball=direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
                certified_mass_susceptibility_ball=(
                    cell.susceptibility_ball
                    / cell.target_molecular_density_ball
                ),
            )
            for direction in hull.normalized_direction_balls
        )
        one_high_quartic = (
            evaluate_chapter6_arb_p2468_correlated_high_cell(
                quartic_cell,
                high_direction_ball=hull.normalized_direction_ball,
            )
        )
    finally:
        ctx.prec = previous

    base_comparison = evidence.base_comparison_matrix
    source_cross_closed = evidence.source_cross_enclosed
    source_support_exhausted = evidence.source_support_exhausted
    common_families = []
    for path in cell.directional_jets:
        multiplier_one = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[1]).upper()),
            math.inf,
        )
        multiplier_two = math.nextafter(
            float(abs(path.multiplier_coefficient_balls[2]).upper()),
            math.inf,
        )
        order_one = np.ones((3, 3), dtype=float)
        order_one[np.diag_indices(3)] += multiplier_one
        order_two = np.eye(3, dtype=float) * multiplier_two
        common_families.append((order_one, order_two))
    tail_cubic = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_quadratic_tensor(
            base_comparison_matrix=base_comparison,
            common_taylor_block_norm_families=tuple(common_families),
            high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=context.target_molecular_density,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    (
        _,
        quartic_base_comparison,
        _,
        _,
        _,
        _,
        quartic_source_cross_closed,
        quartic_source_support_exhausted,
    ) = matched_checker._source_cross_data(
        source_cross_root,
        projected_spectral_gap_lower=quartic_cell.spectral_gap_lower,
        generator_displacement_upper=(
            quartic_cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=(
            quartic_cell.lambda_displacement_upper_bound
        ),
    )
    quartic_common_families = []
    for path in quartic_cell.directional_jets:
        multipliers = tuple(
            math.nextafter(
                float(abs(value).upper()),
                math.inf,
            )
            for value in path.multiplier_coefficient_balls[1:4]
        )
        order_one = np.ones((3, 3), dtype=float)
        order_one[np.diag_indices(3)] += multipliers[0]
        order_two = np.eye(3, dtype=float) * multipliers[1]
        order_three = np.eye(3, dtype=float) * multipliers[2]
        quartic_common_families.append(
            (order_one, order_two, order_three)
        )
    tail_one_high_quartic = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_tensor(
            base_comparison_matrix=quartic_base_comparison,
            common_taylor_block_norm_families=tuple(
                quartic_common_families
            ),
            high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=context.target_molecular_density,
            frame=chapter6_p2468_anchored_cubic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    tail_two_high_quartic = (
        evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor(
            base_comparison_matrix=base_comparison,
            common_taylor_block_norm_families=tuple(common_families),
            first_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            second_high_block_norm_matrix=np.ones((3, 3), dtype=float),
            endpoint_block_index=0,
            activity_prefactor=context.activity_prefactor,
            molecular_density=context.target_molecular_density,
            projected_jets=quartic.directional_jets,
            frame=chapter6_p2468_anchored_quadratic_frame(),
            precision_bits=CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        )
    )
    cubic_tail_closed = bool(
        source_cross_closed
        and source_support_exhausted
        and tail_cubic.closed
    )
    total_fixed_cubic = math.nextafter(
        cubic.tensor.frobenius_norm_upper_bound
        + tail_cubic.fixed_slot_quadratic_frobenius_upper,
        math.inf,
    )
    total_embedded_cubic = math.nextafter(
        math.sqrt(3.0) * total_fixed_cubic,
        math.inf,
    )
    cubic_sector = math.nextafter(
        total_embedded_cubic * math.sqrt(square_sum),
        math.inf,
    )
    total_fixed_two_high_quartic = math.nextafter(
        quartic.fixed_slot_low_pair_frobenius_upper
        + tail_two_high_quartic.fixed_slot_quadratic_frobenius_upper,
        math.inf,
    )
    quartic_sector = math.nextafter(
        math.sqrt(6.0)
        * total_fixed_two_high_quartic
        * square_sum,
        math.inf,
    )
    finite_cubic_closed = bool(
        cell.closed
        and hull.closed
        and cubic.closed
    )
    cubic_closed = bool(
        finite_cubic_closed
        and cubic_tail_closed
        and cubic_sector < CHAPTER5_HIGH_CUBIC_ALLOWABLE_C3
    )
    one_high_quartic_tail_closed = bool(
        quartic_source_cross_closed
        and quartic_source_support_exhausted
        and tail_one_high_quartic.closed
    )
    total_fixed_one_high_quartic = math.nextafter(
        one_high_quartic.tensor.frobenius_norm_upper_bound
        + tail_one_high_quartic.fixed_slot_cubic_frobenius_upper,
        math.inf,
    )
    one_high_quartic_sector = math.nextafter(
        2.0 * total_fixed_one_high_quartic * math.sqrt(square_sum),
        math.inf,
    )
    finite_one_high_quartic_closed = bool(
        quartic_cell.closed
        and hull.closed
        and one_high_quartic.closed
    )
    one_high_quartic_closed = bool(
        finite_one_high_quartic_closed
        and one_high_quartic_tail_closed
        and one_high_quartic_sector
        < CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_ONE_HIGH
    )
    two_high_quartic_tail_closed = bool(
        source_cross_closed
        and source_support_exhausted
        and tail_two_high_quartic.closed
    )
    quartic_closed = bool(
        cell.closed
        and hull.closed
        and quartic.closed
        and two_high_quartic_tail_closed
        and quartic_sector < CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_TWO_HIGH
    )
    normalized_diagonal_responses = tuple(
        math.nextafter(
            float(abs(jet.fixed_mass_two_high_series[0]).upper()),
            math.inf,
        )
        for jet in high_diagonal_jets
    )
    weight_square_uppers = tuple(
        math.nextafter(
            math.nextafter(
                2.0 * context.target_molecular_density,
                math.inf,
            )
            * math.nextafter(
                (2.0 * degree + 1.0)
                * -chapter6_onsager_even_eigenvalue_closed_form(degree),
                math.inf,
            ),
            math.inf,
        )
        for degree in high_degrees
    )
    high_response_tail_closed = bool(
        source_cross_closed
        and source_support_exhausted
        and tail_two_high_quartic.closed
    )
    high_trace = certify_chapter5_wlc_high_block_trace(
        high_degrees=high_degrees,
        normalized_diagonal_response_uppers=(
            normalized_diagonal_responses
        ),
        generator_weight_square_uppers=weight_square_uppers,
        total_weight_square_sum_upper=square_sum,
        projection_tail_normalized_response_upper=(
            tail_two_high_quartic.maximum_base_response_exterior_upper
        ),
        every_explicit_diagonal_enclosed=bool(
            len(high_diagonal_jets) == len(high_degrees)
            and all(jet.closed for jet in high_diagonal_jets)
        ),
        total_weight_tail_enclosed=tail.closed,
        projection_tail_enclosed=high_response_tail_closed,
        positive_fixed_mass_response_certified=bool(
            all(
                jet.fixed_mass_schur_complement_enclosed
                and float(jet.mass_susceptibility_ball.lower()) > 0.0
                for jet in high_diagonal_jets
            )
        ),
    )
    complete_high_response = high_trace.complete_high_response_upper
    high_block_closed = bool(
        cell.closed
        and hull.closed
        and high_trace.closed
        and math.isfinite(complete_high_response)
        and 0.0 <= complete_high_response < CHAPTER5_HIGH_RESPONSE_ALLOWABLE
    )
    angular_tail_closed = bool(
        cubic_closed
        and one_high_quartic_closed
        and quartic_closed
    )
    center_low_response, center_low_closed = (
        _certified_center_low_response(source)
    )
    source_root, source_tail = _reconstruct_source_tail(source)
    finite_residual = source_root.result.max_abs_residual
    low_residual = math.nextafter(
        math.sqrt(4.0) * finite_residual,
        math.inf,
    )
    finite_high_mode_count = len(
        source_root.result.state.field_coefficients
    ) - 4
    high_residual = math.nextafter(
        source_tail.energy_residual_bound
        + math.sqrt(float(finite_high_mode_count)) * finite_residual,
        math.inf,
    )
    low_ball = low_ball_checker._evaluate_full_report(worker_count=1)
    source_completion = certify_chapter5_wlc_source_completion(
        center_low_response_bound=center_low_response,
        high_response_on_ball=complete_high_response,
        low_residual_bound=low_residual,
        high_residual_bound=high_residual,
        low_radius=CHAPTER5_SOURCE_LOW_RADIUS,
        high_radius=CHAPTER5_SOURCE_HIGH_RADIUS,
        certified_working_radius=low_ball.physical_energy_radius,
        low_cubic_response_bound=low_ball.center_cubic_frobenius_upper,
        high_cubic_response_bound=cubic_sector,
        low_quartic_response_bound=(
            low_ball.maximum_selected_budget_value
        ),
        one_high_quartic_response_bound=one_high_quartic_sector,
        two_high_quartic_response_bound=quartic_sector,
        center_low_block_certified=center_low_closed,
        high_block_certified=high_block_closed,
        residual_certified=bool(
            source_root.converged
            and source_tail.closed
            and source_root.result.max_abs_residual < 1e-8
        ),
        low_cubic_certified=low_ball.center_cubic_certified,
        high_cubic_certified=cubic_closed,
        low_quartic_certified=bool(
            low_ball.closed
            and low_ball.hessian_variation_certified
        ),
        one_high_quartic_certified=one_high_quartic_closed,
        two_high_quartic_certified=quartic_closed,
        positive_block_structure_certified=bool(
            center_low_closed
            and high_trace.positive_fixed_mass_response_certified
        ),
        tensor_domain_low_radius=CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
        tensor_domain_high_radius=CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS,
    )
    source_slacks = source_completion.radii_certificate.invariance_slacks
    return Chapter5WLCHighCubicPilotRow(
        source_maximum_degree=400,
        source_root_residual=source.root_max_abs_residual,
        source_field_tail_linf_upper=source_tail_linf,
        maximum_angular_degree=maximum_degree,
        high_degrees=high_degrees,
        high_generator_square_sum_upper=square_sum,
        high_base_radius=CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS,
        fixed_slot_one_high_cubic_upper=(
            cubic.tensor.frobenius_norm_upper_bound
        ),
        one_high_cubic_projection_tail_upper=(
            tail_cubic.fixed_slot_quadratic_frobenius_upper
        ),
        embedded_one_high_cubic_upper=total_embedded_cubic,
        complete_one_high_cubic_sector_upper=cubic_sector,
        fixed_slot_one_high_quartic_upper=(
            one_high_quartic.tensor.frobenius_norm_upper_bound
        ),
        one_high_quartic_projection_tail_upper=(
            tail_one_high_quartic.fixed_slot_cubic_frobenius_upper
        ),
        complete_one_high_quartic_sector_upper=(
            one_high_quartic_sector
        ),
        fixed_slot_two_high_quartic_upper=(
            quartic.fixed_slot_low_pair_frobenius_upper
        ),
        two_high_quartic_projection_tail_upper=(
            tail_two_high_quartic.fixed_slot_quadratic_frobenius_upper
        ),
        complete_two_high_quartic_sector_upper=quartic_sector,
        explicit_high_diagonal_trace_upper=(
            high_trace.explicit_diagonal_trace_upper
        ),
        projection_tail_high_trace_upper=(
            high_trace.projection_tail_trace_upper
        ),
        complete_high_response_on_ball_upper=complete_high_response,
        source_tail_residual_upper=source_tail.energy_residual_bound,
        source_low_residual_upper=low_residual,
        source_high_residual_upper=high_residual,
        source_low_radius=source_completion.low_radius,
        source_high_radius=source_completion.high_radius,
        low_cubic_response_upper=low_ball.center_cubic_frobenius_upper,
        low_quartic_response_upper=(
            low_ball.maximum_selected_budget_value
        ),
        source_total_variation_upper=(
            source_completion.total_low_block_variation_bound
        ),
        source_low_invariance_slack_lower=float(source_slacks[0]),
        source_high_invariance_slack_lower=float(source_slacks[1]),
        source_weighted_contraction_upper=(
            source_completion.radii_certificate.weighted_contraction_bound
        ),
        allowable_one_high_cubic_upper=CHAPTER5_HIGH_CUBIC_ALLOWABLE_C3,
        allowable_one_high_quartic_upper=(
            CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_ONE_HIGH
        ),
        allowable_two_high_quartic_upper=(
            CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_TWO_HIGH
        ),
        allowable_high_response_on_ball_upper=(
            CHAPTER5_HIGH_RESPONSE_ALLOWABLE
        ),
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        p2468_center_cell_enclosed=cell.closed,
        normalized_high_hull_enclosed=hull.closed,
        high_base_ball_enclosed=bool(
            cell.closed
            and quartic_cell.closed
            and hull.closed
            and tail.closed
        ),
        one_high_cubic_finite_projection_enclosed=finite_cubic_closed,
        one_high_quartic_finite_projection_enclosed=(
            finite_one_high_quartic_closed
        ),
        two_high_quartic_finite_projection_enclosed=quartic_closed,
        one_high_cubic_projection_tail_enclosed=cubic_tail_closed,
        one_high_quartic_projection_tail_enclosed=(
            one_high_quartic_tail_closed
        ),
        two_high_quartic_projection_tail_enclosed=(
            two_high_quartic_tail_closed
        ),
        angular_projection_tail_enclosed=angular_tail_closed,
        full_low_ball_enclosed=angular_tail_closed,
        high_response_projection_tail_enclosed=(
            high_response_tail_closed
        ),
        high_block_on_ball_enclosed=high_block_closed,
        source_radii_closed=source_completion.algebraic_radii_closed,
        continuum_source_enclosed=source_completion.source_enclosed,
        source_completion=source_completion,
        status=(
            "continuum_source_closed"
            if source_completion.source_enclosed
            else "continuum_source_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter5WLCHighCubicPilotRow:
    degrees = tuple(range(10, 121, 2))
    source_completion = certify_chapter5_wlc_source_completion(
        center_low_response_bound=0.5753919033964776,
        high_response_on_ball=0.035,
        low_residual_bound=6.4e-12,
        high_residual_bound=0.0011068427,
        low_radius=CHAPTER5_SOURCE_LOW_RADIUS,
        high_radius=CHAPTER5_SOURCE_HIGH_RADIUS,
        certified_working_radius=0.004 / 1.9276254511878403,
        low_cubic_response_bound=2.15062450208,
        high_cubic_response_bound=22.5,
        low_quartic_response_bound=39957.8916935803,
        one_high_quartic_response_bound=42.0,
        two_high_quartic_response_bound=103.0,
        center_low_block_certified=True,
        high_block_certified=True,
        residual_certified=True,
        low_cubic_certified=True,
        high_cubic_certified=True,
        low_quartic_certified=True,
        one_high_quartic_certified=True,
        two_high_quartic_certified=True,
        positive_block_structure_certified=True,
        tensor_domain_low_radius=CHAPTER5_HIGH_CUBIC_LOW_RADIUS,
        tensor_domain_high_radius=CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS,
    )
    source_slacks = source_completion.radii_certificate.invariance_slacks
    return Chapter5WLCHighCubicPilotRow(
        source_maximum_degree=400,
        source_root_residual=3.2e-12,
        source_field_tail_linf_upper=1e-10,
        maximum_angular_degree=60,
        high_degrees=degrees,
        high_generator_square_sum_upper=0.42,
        high_base_radius=CHAPTER5_HIGH_CUBIC_HIGH_BASE_RADIUS,
        fixed_slot_one_high_cubic_upper=20.0,
        one_high_cubic_projection_tail_upper=1.0,
        embedded_one_high_cubic_upper=math.sqrt(3.0) * 21.0,
        complete_one_high_cubic_sector_upper=22.5,
        fixed_slot_one_high_quartic_upper=30.0,
        one_high_quartic_projection_tail_upper=2.0,
        complete_one_high_quartic_sector_upper=42.0,
        fixed_slot_two_high_quartic_upper=100.0,
        two_high_quartic_projection_tail_upper=4.0,
        complete_two_high_quartic_sector_upper=103.0,
        explicit_high_diagonal_trace_upper=0.010,
        projection_tail_high_trace_upper=0.025,
        complete_high_response_on_ball_upper=0.035,
        source_tail_residual_upper=0.0011068427,
        source_low_residual_upper=6.4e-12,
        source_high_residual_upper=0.0011068427,
        source_low_radius=source_completion.low_radius,
        source_high_radius=source_completion.high_radius,
        low_cubic_response_upper=2.15062450208,
        low_quartic_response_upper=39957.8916935803,
        source_total_variation_upper=(
            source_completion.total_low_block_variation_bound
        ),
        source_low_invariance_slack_lower=float(source_slacks[0]),
        source_high_invariance_slack_lower=float(source_slacks[1]),
        source_weighted_contraction_upper=(
            source_completion.radii_certificate.weighted_contraction_bound
        ),
        allowable_one_high_cubic_upper=CHAPTER5_HIGH_CUBIC_ALLOWABLE_C3,
        allowable_one_high_quartic_upper=(
            CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_ONE_HIGH
        ),
        allowable_two_high_quartic_upper=(
            CHAPTER5_HIGH_CUBIC_ALLOWABLE_C4_TWO_HIGH
        ),
        allowable_high_response_on_ball_upper=(
            CHAPTER5_HIGH_RESPONSE_ALLOWABLE
        ),
        elapsed_seconds=0.0,
        authoritative_source_evaluated=False,
        p2468_center_cell_enclosed=True,
        normalized_high_hull_enclosed=True,
        high_base_ball_enclosed=True,
        one_high_cubic_finite_projection_enclosed=True,
        one_high_quartic_finite_projection_enclosed=True,
        two_high_quartic_finite_projection_enclosed=True,
        one_high_cubic_projection_tail_enclosed=True,
        one_high_quartic_projection_tail_enclosed=True,
        two_high_quartic_projection_tail_enclosed=True,
        angular_projection_tail_enclosed=True,
        full_low_ball_enclosed=True,
        high_response_projection_tail_enclosed=True,
        high_block_on_ball_enclosed=True,
        source_radii_closed=source_completion.algebraic_radii_closed,
        continuum_source_enclosed=source_completion.source_enclosed,
        source_completion=source_completion,
        status="continuum_source_closed",
    )


def _failed_gate(
    row: Chapter5WLCHighCubicPilotRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.source_maximum_degree == 400
        and 0.0 <= row.source_root_residual < 1e-8
        and row.maximum_angular_degree == 60
        and row.high_degrees == tuple(range(10, 121, 2))
    ):
        return "configuration"
    diagnostics = (
        row.source_field_tail_linf_upper,
        row.high_generator_square_sum_upper,
        row.high_base_radius,
        row.fixed_slot_one_high_cubic_upper,
        row.one_high_cubic_projection_tail_upper,
        row.embedded_one_high_cubic_upper,
        row.complete_one_high_cubic_sector_upper,
        row.fixed_slot_one_high_quartic_upper,
        row.one_high_quartic_projection_tail_upper,
        row.complete_one_high_quartic_sector_upper,
        row.fixed_slot_two_high_quartic_upper,
        row.two_high_quartic_projection_tail_upper,
        row.complete_two_high_quartic_sector_upper,
        row.explicit_high_diagonal_trace_upper,
        row.projection_tail_high_trace_upper,
        row.complete_high_response_on_ball_upper,
        row.source_tail_residual_upper,
        row.source_low_residual_upper,
        row.source_high_residual_upper,
        row.source_low_radius,
        row.source_high_radius,
        row.low_cubic_response_upper,
        row.low_quartic_response_upper,
        row.source_total_variation_upper,
        row.source_weighted_contraction_upper,
        row.allowable_one_high_cubic_upper,
        row.allowable_one_high_quartic_upper,
        row.allowable_two_high_quartic_upper,
        row.allowable_high_response_on_ball_upper,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.p2468_center_cell_enclosed
        and row.normalized_high_hull_enclosed
        and row.high_base_ball_enclosed
        and row.one_high_cubic_finite_projection_enclosed
        and row.one_high_quartic_finite_projection_enclosed
        and row.two_high_quartic_finite_projection_enclosed
        and row.one_high_cubic_projection_tail_enclosed
        and row.one_high_quartic_projection_tail_enclosed
        and row.two_high_quartic_projection_tail_enclosed
        and row.angular_projection_tail_enclosed
        and row.full_low_ball_enclosed
        and row.complete_one_high_cubic_sector_upper
        < row.allowable_one_high_cubic_upper
        and row.complete_one_high_quartic_sector_upper
        < row.allowable_one_high_quartic_upper
        and row.complete_two_high_quartic_sector_upper
        < row.allowable_two_high_quartic_upper
    ):
        return "finite_projection"
    if not (
        row.high_response_projection_tail_enclosed
        and row.high_block_on_ball_enclosed
        and row.complete_high_response_on_ball_upper
        < row.allowable_high_response_on_ball_upper
    ):
        return "high_block"
    if not (
        row.source_low_radius > 0.0
        and row.source_low_radius <= CHAPTER5_HIGH_CUBIC_LOW_RADIUS
        and row.source_high_radius > 0.0
        and row.source_high_radius <= row.high_base_radius
        and math.hypot(row.source_low_radius, row.source_high_radius)
        < 0.004 / 1.9276254511878403
        and row.source_total_variation_upper >= 0.0
        and row.source_low_invariance_slack_lower > 0.0
        and row.source_high_invariance_slack_lower > 0.0
        and row.source_weighted_contraction_upper < 1.0
        and row.source_radii_closed
        and row.continuum_source_enclosed
        and row.status == "continuum_source_closed"
    ):
        return "source_completion"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter5WLCHighCubicPilotRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(
        "complete_one_high_cubic_sector_upper="
        f"{row.complete_one_high_cubic_sector_upper:.15g}"
    )
    print(
        "one_high_cubic_projection_tail_upper="
        f"{row.one_high_cubic_projection_tail_upper:.15g}"
    )
    print(
        "complete_one_high_quartic_sector_upper="
        f"{row.complete_one_high_quartic_sector_upper:.15g}"
    )
    print(
        "one_high_quartic_projection_tail_upper="
        f"{row.one_high_quartic_projection_tail_upper:.15g}"
    )
    print(
        "complete_two_high_quartic_sector_upper="
        f"{row.complete_two_high_quartic_sector_upper:.15g}"
    )
    print(
        "two_high_quartic_projection_tail_upper="
        f"{row.two_high_quartic_projection_tail_upper:.15g}"
    )
    print(
        "explicit_high_diagonal_trace_upper="
        f"{row.explicit_high_diagonal_trace_upper:.15g}"
    )
    print(
        "projection_tail_high_trace_upper="
        f"{row.projection_tail_high_trace_upper:.15g}"
    )
    print(
        "complete_high_response_on_ball_upper="
        f"{row.complete_high_response_on_ball_upper:.15g}"
    )
    print(
        "angular_projection_tail_enclosed="
        f"{int(row.angular_projection_tail_enclosed)}"
    )
    print(f"full_low_ball_enclosed={int(row.full_low_ball_enclosed)}")
    print(f"high_block_on_ball_enclosed={int(row.high_block_on_ball_enclosed)}")
    print(f"source_radii_closed={int(row.source_radii_closed)}")
    print(
        "source_weighted_contraction_upper="
        f"{row.source_weighted_contraction_upper:.15g}"
    )
    print(
        "source_low_invariance_slack_lower="
        f"{row.source_low_invariance_slack_lower:.15g}"
    )
    print(
        "source_high_invariance_slack_lower="
        f"{row.source_high_invariance_slack_lower:.15g}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: Chapter 5 continuum stationary source enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
