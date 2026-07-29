"""Arb enclosure of finite full-sphere fixed-mass WLC response blocks.

At an axisymmetric source, signed spherical-harmonic order is conserved by the
unperturbed WLC generator.  The second response to a field direction of one
fixed signed order therefore only visits the axisymmetric source sector and
that signed-order sector.  This module uses that selection rule to replace one
large full-sphere matrix jet by small, independently enclosed Arb jets.

The returned matrix is the interaction-energy response

``B_m = W_m**(1/2) chi_m W_m**(1/2)``,

where ``chi_m`` is the fixed-molecular-density orientational susceptibility.
The response-normalized stability operator is isospectral to ``I - B_m``.
Rotational ``m = +/-1`` blocks still contain a Goldstone eigenvalue at one and
must be quotiented before any coercivity claim is made.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCArbFullSphereResponseBlock:
    """One signed-order finite response block reconstructed from Arb rays."""

    signed_order: int
    field_indices: np.ndarray
    restricted_basis_indices: np.ndarray
    restricted_basis_dimension: int
    direction_count: int
    direction_vectors: tuple[tuple[int, ...], ...]
    directional_jets: tuple[Any, ...]
    matrix_balls: tuple[tuple[Any, ...], ...]
    midpoint_matrix: np.ndarray
    maximum_interval_radius: float
    maximum_generator_absolute_error: float
    generator_cross_order_defect: float
    first_insertion_selection_defect: float
    selection_tolerance: float
    every_directional_jet_enclosed: bool
    signed_order_selection_validated: bool
    infinite_length_sum_certified: bool
    finite_angular_interval_certified: bool
    goldstone_quotient_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.restricted_basis_dimension >= 1
            and self.direction_count
            == len(self.field_indices) * (len(self.field_indices) + 1) // 2
            and self.every_directional_jet_enclosed
            and self.signed_order_selection_validated
            and self.infinite_length_sum_certified
            and math.isfinite(self.maximum_interval_radius)
            and math.isfinite(self.maximum_generator_absolute_error)
            and self.maximum_generator_absolute_error >= 0.0
            and not self.finite_angular_interval_certified
            and not self.goldstone_quotient_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_arb_full_sphere_response_block_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCArbResponseBlockCurvature:
    """Finite-center physical-curvature bound for one signed-order block."""

    signed_order: int
    dimension: int
    precision_bits: int
    input_ulps: int
    trial_lower_ratio: float
    rotation_reduced_curvature_lower_bound: float
    minimum_pivot_lower_bound: float
    maximum_pivot_radius: float
    first_failed_pivot: int | None
    trace_upper_bound: float
    goldstone_rayleigh_lower_bound: float
    trace_rayleigh_remainder_upper: float
    goldstone_sector: bool
    fixed_mass_response_psd: bool
    finite_center_response_enclosed: bool
    shifted_ldlt_positive: bool
    goldstone_remainder_bound_certified: bool
    finite_center_rotation_reduced_bound_certified: bool
    exact_stationary_source_transferred: bool
    exact_continuum_gaunt_transferred: bool
    continuum_high_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.fixed_mass_response_psd
            and self.finite_center_response_enclosed
            and (
                self.shifted_ldlt_positive
                or self.goldstone_remainder_bound_certified
            )
            and self.finite_center_rotation_reduced_bound_certified
            and math.isfinite(self.rotation_reduced_curvature_lower_bound)
            and not self.exact_stationary_source_transferred
            and not self.exact_continuum_gaunt_transferred
            and not self.continuum_high_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_arb_response_block_curvature_certified"
        )


@dataclass(frozen=True)
class Chapter5WLCArbFullSphereFiniteAtlas:
    """All signed-order finite-center response certificates."""

    maximum_degree: int
    signed_orders: tuple[int, ...]
    response_blocks: tuple[Chapter5WLCArbFullSphereResponseBlock, ...]
    curvature_certificates: tuple[
        Chapter5WLCArbResponseBlockCurvature,
        ...,
    ]
    signed_order_count: int
    total_direction_count: int
    trial_lower_ratio: float
    maximum_interval_radius: float
    maximum_generator_absolute_error: float
    maximum_selection_defect: float
    finite_center_rotation_reduced_atlas_certified: bool
    exact_stationary_source_transferred: bool
    exact_continuum_gaunt_transferred: bool
    continuum_high_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.signed_order_count == len(self.signed_orders)
            and self.signed_order_count == len(self.response_blocks)
            and self.signed_order_count == len(self.curvature_certificates)
            and self.finite_center_rotation_reduced_atlas_certified
            and math.isfinite(self.maximum_generator_absolute_error)
            and self.maximum_generator_absolute_error >= 0.0
            and all(block.closed for block in self.response_blocks)
            and all(
                certificate.closed
                for certificate in self.curvature_certificates
            )
            and not self.exact_stationary_source_transferred
            and not self.exact_continuum_gaunt_transferred
            and not self.continuum_high_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_arb_full_sphere_finite_atlas_certified"
        )


def _readonly(values: object, *, integer: bool = False) -> np.ndarray:
    result = np.asarray(values, dtype=int if integer else float).copy()
    result.setflags(write=False)
    return result


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _validated_source_arrays(
    *,
    generator: object,
    gaunt_tensors: object,
    mode_orders: object,
    interaction_weights: object,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    generator_values = np.asarray(generator, dtype=float)
    if (
        generator_values.ndim != 2
        or generator_values.shape[0] != generator_values.shape[1]
        or np.any(~np.isfinite(generator_values))
    ):
        raise ValueError("generator must be finite and square")
    dimension = generator_values.shape[0]
    orders = np.asarray(mode_orders, dtype=int)
    if orders.shape != (dimension,):
        raise ValueError("mode_orders must contain every generator basis mode")
    try:
        gaunts = tuple(np.asarray(value, dtype=float) for value in gaunt_tensors)
    except TypeError as error:
        raise TypeError("gaunt_tensors must be a finite matrix sequence") from error
    if len(gaunts) != dimension:
        raise ValueError("gaunt_tensors must contain every basis multiplication")
    if any(
        matrix.shape != (dimension, dimension)
        or np.any(~np.isfinite(matrix))
        for matrix in gaunts
    ):
        raise ValueError("every Gaunt tensor must be finite and square")
    weights = np.asarray(interaction_weights, dtype=float)
    if weights.shape != (dimension - 1,):
        raise ValueError(
            "interaction_weights must contain every nonconstant field mode"
        )
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("interaction_weights must be finite and positive")
    return generator_values, gaunts, orders, weights


def _signed_order_restriction(
    *,
    generator: np.ndarray,
    gaunts: tuple[np.ndarray, ...],
    orders: np.ndarray,
    signed_order: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    field_indices = np.flatnonzero(orders[1:] == signed_order)
    if not len(field_indices):
        raise ValueError("signed_order is absent from the nonconstant basis")
    axisymmetric = np.flatnonzero(orders == 0)
    selected_basis = field_indices + 1
    if signed_order == 0:
        retained = axisymmetric
    else:
        retained = np.sort(np.concatenate((axisymmetric, selected_basis)))
    restricted_generator = generator[np.ix_(retained, retained)]
    restricted_gaunts = tuple(
        gaunts[index + 1][np.ix_(retained, retained)]
        for index in field_indices
    )
    return restricted_generator, restricted_gaunts, field_indices, retained


def _direction_design(dimension: int) -> tuple[tuple[int, ...], ...]:
    directions: list[tuple[int, ...]] = []
    for axis in range(dimension):
        direction = [0] * dimension
        direction[axis] = 1
        directions.append(tuple(direction))
    for first, second in itertools.combinations(range(dimension), 2):
        direction = [0] * dimension
        direction[first] = 1
        direction[second] = 1
        directions.append(tuple(direction))
    return tuple(directions)


def evaluate_chapter5_wlc_arb_full_sphere_response_block(
    *,
    generator: object,
    generator_absolute_error_bounds: object | None = None,
    gaunt_tensors: object,
    mode_orders: object,
    interaction_weights: object,
    signed_order: int,
    lambda_effective: float,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
    selection_tolerance: float = 2e-12,
) -> Chapter5WLCArbFullSphereResponseBlock:
    """Enclose ``B_m`` from axes and pair rays in one signed-order sector.

    This closes the all-chain-length sum when ``exact_infinite_length`` is
    true.  It does not by itself enclose exact continuum Gaunt coefficients,
    transport the displayed source to the exact stationary source, or remove
    the two rotational Goldstone directions.
    """

    if isinstance(signed_order, bool) or not isinstance(signed_order, Integral):
        raise TypeError("signed_order must be an integer")
    order = int(signed_order)
    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be a boolean")
    if (
        isinstance(infinite_geometric_split_length, bool)
        or not isinstance(infinite_geometric_split_length, Integral)
        or int(infinite_geometric_split_length) < 0
    ):
        raise ValueError(
            "infinite_geometric_split_length must be a nonnegative integer"
        )
    multiplier = float(lambda_effective)
    if not math.isfinite(multiplier):
        raise ValueError("lambda_effective must be finite")
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(
        target_molecular_density,
        "target_molecular_density",
    )
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    tolerance = _positive_real(selection_tolerance, "selection_tolerance")
    generator_values, gaunts, orders, weights = _validated_source_arrays(
        generator=generator,
        gaunt_tensors=gaunt_tensors,
        mode_orders=mode_orders,
        interaction_weights=interaction_weights,
    )
    if generator_absolute_error_bounds is None:
        generator_errors = np.zeros_like(generator_values)
    else:
        generator_errors = np.asarray(
            generator_absolute_error_bounds,
            dtype=float,
        )
        if generator_errors.shape != generator_values.shape:
            raise ValueError(
                "generator_absolute_error_bounds must match the generator"
            )
        if np.any(~np.isfinite(generator_errors)) or np.any(
            generator_errors < 0.0
        ):
            raise ValueError(
                "generator_absolute_error_bounds must be finite and "
                "nonnegative"
            )
        if not np.array_equal(generator_errors, generator_errors.T):
            raise ValueError(
                "generator_absolute_error_bounds must be exactly symmetric"
            )
        cross_order_errors = orders[:, None] != orders[None, :]
        if np.any(generator_errors[cross_order_errors] != 0.0):
            raise ValueError(
                "generator_absolute_error_bounds cannot cross signed order"
            )
    (
        restricted_generator,
        restricted_gaunts,
        field_indices,
        retained,
    ) = _signed_order_restriction(
        generator=generator_values,
        gaunts=gaunts,
        orders=orders,
        signed_order=order,
    )
    restricted_generator_errors = generator_errors[np.ix_(retained, retained)]
    different_orders = orders[:, None] != orders[None, :]
    generator_defect = float(
        np.max(np.abs(generator_values[different_orders]))
        if np.any(different_orders)
        else 0.0
    )
    axisymmetric = np.flatnonzero(orders == 0)
    allowed_target = np.flatnonzero(orders == order)
    forbidden_target = np.setdiff1d(
        np.arange(len(orders), dtype=int),
        allowed_target,
    )
    insertion_defect = max(
        (
            float(
                np.max(
                    np.abs(
                        gaunts[index + 1][
                            np.ix_(forbidden_target, axisymmetric)
                        ]
                    )
                )
            )
            for index in field_indices
        ),
        default=0.0,
    )
    selection_validated = bool(
        generator_defect <= tolerance and insertion_defect <= tolerance
    )
    if not selection_validated:
        raise ValueError(
            "axisymmetric signed-order selection defects exceed tolerance"
        )
    block_weights = tuple(float(weights[index]) for index in field_indices)
    directions = _direction_design(len(field_indices))
    jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=restricted_generator,
            generator_absolute_error_bounds=restricted_generator_errors,
            gaunt_matrices=restricted_gaunts,
            interaction_weights=block_weights,
            direction_coordinates=direction,
            lambda_effective=multiplier,
            activity_prefactor=activity,
            target_molecular_density=density,
            spectral_gap_lower=gap,
            length_cutoff=cutoff,
            precision_bits=precision,
            normalize_direction_coordinates=True,
            exact_infinite_length=exact_infinite_length,
            infinite_geometric_split_length=int(
                infinite_geometric_split_length
            ),
            maximum_order=2,
        )
        for direction in directions
    )
    every_jet_enclosed = bool(
        len(jets) == len(directions) and all(jet.closed for jet in jets)
    )
    if not every_jet_enclosed:
        raise RuntimeError("at least one signed-order response ray did not close")

    dimension = len(field_indices)
    matrix: list[list[Any | None]] = [
        [None for _ in range(dimension)] for _ in range(dimension)
    ]
    for axis in range(dimension):
        matrix[axis][axis] = jets[axis].normalized_second_derivative_ball
    for ray_index, (first, second) in enumerate(
        itertools.combinations(range(dimension), 2),
        start=dimension,
    ):
        pair_unit = jets[ray_index].normalized_second_derivative_ball
        cross = (
            2 * pair_unit - matrix[first][first] - matrix[second][second]
        ) / 2
        matrix[first][second] = cross
        matrix[second][first] = cross
    matrix_balls = tuple(
        tuple(value for value in row if value is not None) for row in matrix
    )
    midpoint = np.asarray(
        [
            [float(value.mid()) for value in row]
            for row in matrix_balls
        ],
        dtype=float,
    )
    midpoint = 0.5 * (midpoint + midpoint.T)
    maximum_radius = max(
        float(value.rad()) for row in matrix_balls for value in row
    )
    infinite_closed = bool(
        exact_infinite_length
        and all(jet.infinite_length_sum_certified for jet in jets)
    )
    midpoint.setflags(write=False)
    closed = bool(
        every_jet_enclosed
        and len(matrix_balls) == dimension
        and all(len(row) == dimension for row in matrix_balls)
        and math.isfinite(maximum_radius)
    )
    return Chapter5WLCArbFullSphereResponseBlock(
        signed_order=order,
        field_indices=_readonly(field_indices, integer=True),
        restricted_basis_indices=_readonly(retained, integer=True),
        restricted_basis_dimension=len(retained),
        direction_count=len(directions),
        direction_vectors=directions,
        directional_jets=jets,
        matrix_balls=matrix_balls,
        midpoint_matrix=midpoint,
        maximum_interval_radius=maximum_radius,
        maximum_generator_absolute_error=float(
            np.max(restricted_generator_errors)
        ),
        generator_cross_order_defect=generator_defect,
        first_insertion_selection_defect=insertion_defect,
        selection_tolerance=tolerance,
        every_directional_jet_enclosed=every_jet_enclosed,
        signed_order_selection_validated=selection_validated,
        infinite_length_sum_certified=infinite_closed,
        finite_angular_interval_certified=False,
        goldstone_quotient_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_arb_full_sphere_response_block_enclosed"
            if closed
            else "chapter5_wlc_arb_full_sphere_response_block_not_enclosed"
        ),
    )


def certify_chapter5_wlc_arb_response_block_curvature(
    block: Chapter5WLCArbFullSphereResponseBlock,
    *,
    trial_lower_ratio: float,
    goldstone_energy_coordinates: object | None = None,
    precision_bits: int = 128,
    input_ulps: int = 2,
) -> Chapter5WLCArbResponseBlockCurvature:
    """Certify ``I-B_m >= gamma`` at the displayed finite source.

    For ``m != +/-1`` this is a direct interval LDL test.  In either rotational
    sector, positivity of the fixed-mass covariance gives

    ``lambda_2(B_m) <= trace(B_m) - Rayleigh_B(y)``,

    for any unit trial vector ``y``.  A supplied approximate rotation tangent
    can therefore bound every non-Goldstone eigenvalue without numerically
    projecting an interval matrix.  Transfer to the exact stationary source
    and exact continuum Gaunt operator remains a separate gate.
    """

    if not isinstance(block, Chapter5WLCArbFullSphereResponseBlock):
        raise TypeError(
            "block must be a Chapter5WLCArbFullSphereResponseBlock"
        )
    if not block.closed:
        raise ValueError("block must be closed")
    trial = float(trial_lower_ratio)
    if (
        isinstance(trial_lower_ratio, bool)
        or not math.isfinite(trial)
        or trial <= 0.0
        or trial >= 1.0
    ):
        raise ValueError("trial_lower_ratio must lie strictly between zero and one")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    ulps = _positive_integer(input_ulps, "input_ulps")
    dimension = len(block.field_indices)
    goldstone = abs(block.signed_order) == 1
    if goldstone and dimension < 2:
        raise ValueError("a Goldstone block must contain a physical complement")
    if goldstone and goldstone_energy_coordinates is None:
        raise ValueError(
            "goldstone_energy_coordinates are required for signed order +/-1"
        )
    if not goldstone and goldstone_energy_coordinates is not None:
        raise ValueError(
            "goldstone_energy_coordinates are only valid for signed order +/-1"
        )

    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        pivots: list[Any] = []
        first_failed: int | None = None
        trace_upper = math.nan
        rayleigh_lower = math.nan
        remainder_upper = math.nan
        shifted_positive = False
        goldstone_bound = False
        if goldstone:
            coordinates = np.asarray(
                goldstone_energy_coordinates,
                dtype=float,
            )
            if coordinates.shape != (dimension,):
                raise ValueError(
                    "goldstone_energy_coordinates must match the block dimension"
                )
            if np.any(~np.isfinite(coordinates)) or not np.any(coordinates):
                raise ValueError(
                    "goldstone_energy_coordinates must be finite and nonzero"
                )
            coordinate_balls = tuple(
                chapter6_enclose_binary64(float(value), ulps)
                for value in coordinates
            )
            norm = sum((value**2 for value in coordinate_balls), arb(0)).sqrt()
            if float(norm.lower()) <= 0.0:
                raise ValueError("Goldstone coordinate norm contains zero")
            unit = tuple(value / norm for value in coordinate_balls)
            rayleigh = arb(0)
            for row in range(dimension):
                for column in range(dimension):
                    rayleigh += (
                        unit[row]
                        * block.matrix_balls[row][column]
                        * unit[column]
                    )
            trace = sum(
                (
                    block.matrix_balls[index][index]
                    for index in range(dimension)
                ),
                arb(0),
            )
            trace_upper = float(trace.upper())
            rayleigh_lower = float(rayleigh.lower())
            remainder_upper = math.nextafter(
                trace_upper - rayleigh_lower,
                math.inf,
            )
            goldstone_bound = bool(
                math.isfinite(remainder_upper)
                and remainder_upper < 1.0 - trial
            )
        else:
            lower = [
                [arb(0) for _ in range(dimension)]
                for _ in range(dimension)
            ]
            shift = chapter6_enclose_binary64(1.0 - trial, ulps)
            for row in range(dimension):
                pivot = shift - block.matrix_balls[row][row]
                for column in range(row):
                    factor = lower[row][column]
                    pivot -= factor * factor * pivots[column]
                pivots.append(pivot)
                if not pivot.is_finite() or float(pivot.lower()) <= 0.0:
                    first_failed = row
                    break
                lower[row][row] = arb(1)
                for target in range(row + 1, dimension):
                    numerator = -block.matrix_balls[target][row]
                    for column in range(row):
                        numerator -= (
                            lower[target][column]
                            * lower[row][column]
                            * pivots[column]
                        )
                    lower[target][row] = numerator / pivot
            shifted_positive = bool(
                first_failed is None
                and len(pivots) == dimension
                and all(float(value.lower()) > 0.0 for value in pivots)
            )
        pivot_lowers = tuple(float(value.lower()) for value in pivots)
        pivot_radii = tuple(float(value.rad()) for value in pivots)
        minimum_pivot = min(pivot_lowers, default=math.nan)
        maximum_pivot_radius = max(pivot_radii, default=math.nan)
    finally:
        ctx.prec = previous_precision

    certified = bool(goldstone_bound if goldstone else shifted_positive)
    return Chapter5WLCArbResponseBlockCurvature(
        signed_order=block.signed_order,
        dimension=dimension,
        precision_bits=precision,
        input_ulps=ulps,
        trial_lower_ratio=trial,
        rotation_reduced_curvature_lower_bound=(
            trial if certified else math.nan
        ),
        minimum_pivot_lower_bound=minimum_pivot,
        maximum_pivot_radius=maximum_pivot_radius,
        first_failed_pivot=first_failed,
        trace_upper_bound=trace_upper,
        goldstone_rayleigh_lower_bound=rayleigh_lower,
        trace_rayleigh_remainder_upper=remainder_upper,
        goldstone_sector=goldstone,
        fixed_mass_response_psd=True,
        finite_center_response_enclosed=True,
        shifted_ldlt_positive=shifted_positive,
        goldstone_remainder_bound_certified=goldstone_bound,
        finite_center_rotation_reduced_bound_certified=certified,
        exact_stationary_source_transferred=False,
        exact_continuum_gaunt_transferred=False,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_arb_response_block_curvature_certified"
            if certified
            else "chapter5_wlc_arb_response_block_curvature_not_certified"
        ),
    )


def evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
    *,
    generator: object,
    generator_absolute_error_bounds: object | None = None,
    gaunt_tensors: object,
    mode_degrees: object,
    mode_orders: object,
    field_coefficients: object,
    interaction_weights: object,
    lambda_effective: float,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    trial_lower_ratio: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
    selection_tolerance: float = 2e-12,
) -> Chapter5WLCArbFullSphereFiniteAtlas:
    """Certify every signed-order block at one displayed axial source."""

    generator_values, _, orders, weights = _validated_source_arrays(
        generator=generator,
        gaunt_tensors=gaunt_tensors,
        mode_orders=mode_orders,
        interaction_weights=interaction_weights,
    )
    degrees = np.asarray(mode_degrees, dtype=int)
    if degrees.shape != orders.shape:
        raise ValueError("mode_degrees and mode_orders must have equal length")
    if np.any(degrees < 0):
        raise ValueError("mode_degrees must be nonnegative")
    field = np.asarray(field_coefficients, dtype=float)
    if field.shape != (len(orders) - 1,) or np.any(~np.isfinite(field)):
        raise ValueError(
            "field_coefficients must contain every finite nonconstant mode"
        )
    if float(np.linalg.norm(field[orders[1:] != 0])) > float(
        selection_tolerance
    ):
        raise ValueError("field_coefficients must describe an axisymmetric source")
    maximum_degree = int(np.max(degrees))
    if maximum_degree < 2 or maximum_degree % 2:
        raise ValueError("maximum resolved degree must be positive and even")
    signed_orders = tuple(
        int(value) for value in sorted(set(orders[1:].tolist()))
    )
    blocks: list[Chapter5WLCArbFullSphereResponseBlock] = []
    certificates: list[Chapter5WLCArbResponseBlockCurvature] = []
    for signed_order in signed_orders:
        block = evaluate_chapter5_wlc_arb_full_sphere_response_block(
            generator=generator_values,
            generator_absolute_error_bounds=generator_absolute_error_bounds,
            gaunt_tensors=gaunt_tensors,
            mode_orders=orders,
            interaction_weights=weights,
            signed_order=signed_order,
            lambda_effective=lambda_effective,
            activity_prefactor=activity_prefactor,
            target_molecular_density=target_molecular_density,
            spectral_gap_lower=spectral_gap_lower,
            length_cutoff=length_cutoff,
            precision_bits=precision_bits,
            exact_infinite_length=exact_infinite_length,
            infinite_geometric_split_length=infinite_geometric_split_length,
            selection_tolerance=selection_tolerance,
        )
        arguments: dict[str, object] = {}
        if abs(signed_order) == 1:
            tangent = []
            for field_index in block.field_indices:
                degree = int(degrees[field_index + 1])
                axial = np.flatnonzero(
                    (degrees[1:] == degree) & (orders[1:] == 0)
                )
                if len(axial) != 1:
                    raise ValueError(
                        "every Goldstone degree must have one axial field"
                    )
                tangent.append(
                    math.sqrt(0.5 * degree * (degree + 1.0))
                    * field[axial[0]]
                    / math.sqrt(weights[field_index])
                )
            arguments["goldstone_energy_coordinates"] = np.asarray(
                tangent,
                dtype=float,
            )
        certificate = certify_chapter5_wlc_arb_response_block_curvature(
            block,
            trial_lower_ratio=trial_lower_ratio,
            precision_bits=precision_bits,
            **arguments,
        )
        blocks.append(block)
        certificates.append(certificate)

    all_certified = bool(
        len(blocks) == len(signed_orders)
        and all(block.closed for block in blocks)
        and all(certificate.closed for certificate in certificates)
    )
    maximum_radius = max(
        (block.maximum_interval_radius for block in blocks),
        default=math.nan,
    )
    maximum_generator_error = max(
        block.maximum_generator_absolute_error for block in blocks
    )
    maximum_selection_defect = max(
        (
            max(
                block.generator_cross_order_defect,
                block.first_insertion_selection_defect,
            )
            for block in blocks
        ),
        default=math.nan,
    )
    return Chapter5WLCArbFullSphereFiniteAtlas(
        maximum_degree=maximum_degree,
        signed_orders=signed_orders,
        response_blocks=tuple(blocks),
        curvature_certificates=tuple(certificates),
        signed_order_count=len(signed_orders),
        total_direction_count=sum(block.direction_count for block in blocks),
        trial_lower_ratio=float(trial_lower_ratio),
        maximum_interval_radius=maximum_radius,
        maximum_generator_absolute_error=maximum_generator_error,
        maximum_selection_defect=maximum_selection_defect,
        finite_center_rotation_reduced_atlas_certified=all_certified,
        exact_stationary_source_transferred=False,
        exact_continuum_gaunt_transferred=False,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_arb_full_sphere_finite_atlas_certified"
            if all_certified
            else "chapter5_wlc_arb_full_sphere_finite_atlas_not_certified"
        ),
    )
