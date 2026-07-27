#!/usr/bin/env python3
"""Check a correlated high-mode response on one source-adjacent P2468 box."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from numbers import Integral
import time

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_high_cell,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_cubic_magnitude_frobenius_upper,
)
from chromonic.odf import axisymmetric_grid
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


CHAPTER6_P10_DEGREE = 10
CHAPTER6_P12_DEGREE = 12
CHAPTER6_P14_DEGREE = 14
CHAPTER6_DIRECT_HIGH_MAXIMUM_DEGREE = 240
CHAPTER6_DIRECT_HIGH_DEGREES = tuple(
    range(CHAPTER6_P10_DEGREE, CHAPTER6_DIRECT_HIGH_MAXIMUM_DEGREE + 1, 2)
)


@dataclass(frozen=True)
class Chapter6WLCP10CorrelatedBoxRow:
    high_degree: int
    precision_bits: int
    base_direction_count: int
    correlated_direction_count: int
    spectral_gap_lower: float
    p10_correlated_frobenius_upper: float
    maximum_directional_response_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_base_cell_enclosed: bool
    correlated_common_paths_enclosed: bool
    p10_direction_input_enclosed: bool
    p10_correlated_one_high_tensor_enclosed: bool
    p10_source_adjacent_budget_positive: bool
    finite_angular_projection_only: bool
    omitted_high_coupling_enclosed: bool
    p10_full_p2468_ball_enclosed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _validated_high_degrees(values: object) -> tuple[int, ...]:
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("high degrees must be a sequence") from error
    if not raw:
        raise ValueError("high degrees must not be empty")
    degrees = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("each high degree must be an even integer")
        degree = int(value)
        if degree not in CHAPTER6_DIRECT_HIGH_DEGREES:
            raise ValueError("each high degree must be even and between 10 and 240")
        degrees.append(degree)
    result = tuple(degrees)
    if tuple(sorted(set(result))) != result:
        raise ValueError("high degrees must be strictly increasing")
    return result


def _restricted_high_gaunt_matrices(
    source_basis: object,
    high_degrees: object,
) -> tuple[np.ndarray, ...]:
    """Build only the high-by-source-by-source Gaunt slices that are used."""

    degrees = _validated_high_degrees(high_degrees)
    source_degrees = np.asarray(source_basis.degrees, dtype=int)
    source_dimension = len(source_degrees)
    source_maximum = int(source_basis.maximum_degree)
    matrices: list[np.ndarray | None] = [None] * len(degrees)
    unresolved = []
    for position, degree in enumerate(degrees):
        if degree <= source_maximum:
            matrices[position] = np.asarray(
                source_basis.gaunt_tensors[
                    degree // 2,
                    :source_dimension,
                    :source_dimension,
                ],
                dtype=float,
            )
        else:
            unresolved.append((position, degree))
    if unresolved:
        maximum_degree = max(degree for _, degree in unresolved)
        quadrature_points = max(512, 8 * maximum_degree + 8)
        grid = axisymmetric_grid(quadrature_points)
        source_vander = np.polynomial.legendre.legvander(
            grid.nodes,
            source_maximum,
        )
        source_values = (
            source_vander[:, source_degrees]
            * np.sqrt(2.0 * source_degrees + 1.0)
        ).T
        unresolved_degrees = np.asarray(
            [degree for _, degree in unresolved],
            dtype=int,
        )
        high_vander = np.polynomial.legendre.legvander(
            grid.nodes,
            maximum_degree,
        )
        high_values = (
            high_vander[:, unresolved_degrees]
            * np.sqrt(2.0 * unresolved_degrees + 1.0)
        ).T
        restricted = np.einsum(
            "kx,ix,jx,x->kij",
            high_values,
            source_values,
            source_values,
            grid.weights,
            optimize=True,
        )
        for (position, _), matrix in zip(unresolved, restricted):
            matrices[position] = matrix
    if any(matrix is None for matrix in matrices):
        raise RuntimeError("every restricted high Gaunt matrix must be built")
    return tuple(np.asarray(matrix, dtype=float) for matrix in matrices)


def _arb_coefficient_block_family_hull(
    block_families: object,
) -> tuple[tuple[object, ...], bool, bool, float]:
    """Enclose every coefficient block family in one entrywise Arb hull."""

    try:
        families = tuple(tuple(family) for family in block_families)
    except TypeError as error:
        raise TypeError("block_families must be a sequence of sequences") from error
    if not families or not families[0]:
        raise ValueError("block_families must not be empty")
    block_count = len(families[0])
    arb, arb_mat, ctx = _load_flint()
    first = families[0][0]
    if not isinstance(first, arb_mat):
        raise TypeError("every coefficient block must be an Arb matrix")
    row_count = first.nrows()
    column_count = first.ncols()
    if row_count <= 0 or column_count <= 0:
        raise ValueError("coefficient blocks must not be empty")
    if any(
        len(family) != block_count
        or any(
            not isinstance(block, arb_mat)
            or block.nrows() != row_count
            or block.ncols() != column_count
            for block in family
        )
        for family in families
    ):
        raise ValueError(
            "every coefficient block family must have matching Arb matrices"
        )

    previous = ctx.prec
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        hull_blocks = []
        for order in range(block_count):
            hull = arb_mat(row_count, column_count)
            for row in range(row_count):
                for column in range(column_count):
                    value = families[0][order][row, column]
                    for family in families[1:]:
                        value = value.union(family[order][row, column])
                    hull[row, column] = value
            hull_blocks.append(hull)
        hull_tuple = tuple(hull_blocks)
        inputs_enclosed = bool(
            all(
                hull_tuple[order][row, column].contains(
                    family[order][row, column]
                )
                for family in families
                for order in range(block_count)
                for row in range(row_count)
                for column in range(column_count)
            )
        )
        hull_finite = bool(
            all(
                block[row, column].is_finite()
                for block in hull_tuple
                for row in range(row_count)
                for column in range(column_count)
            )
        )
        maximum_radius = math.nextafter(
            max(
                float(block[row, column].rad())
                for block in hull_tuple
                for row in range(row_count)
                for column in range(column_count)
            ),
            math.inf,
        )
    finally:
        ctx.prec = previous
    return hull_tuple, inputs_enclosed, hull_finite, maximum_radius


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--high-degree",
        choices=CHAPTER6_DIRECT_HIGH_DEGREES,
        default=CHAPTER6_P10_DEGREE,
        type=int,
    )
    return parser.parse_args(argv)


def _evaluate_full_rows(
    high_degrees: object,
) -> tuple[Chapter6WLCP10CorrelatedBoxRow, ...]:
    return _evaluate_root_rows(
        source_checker._authoritative_l60_root(),
        high_degrees,
    )


def _evaluate_root_rows(
    root: object,
    high_degrees: object,
) -> tuple[Chapter6WLCP10CorrelatedBoxRow, ...]:
    _, _, rows = _evaluate_root_batch(root, high_degrees)
    return rows


def _evaluate_root_batch(
    root: object,
    high_degrees: object,
    *,
    coordinate_bounds: tuple[tuple[float, float], ...] | None = None,
) -> tuple[object, object, tuple[Chapter6WLCP10CorrelatedBoxRow, ...]]:
    degrees = _validated_high_degrees(high_degrees)
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if not getattr(root, "converged", False):
        raise ValueError("the source root must be converged")
    context = box_checker._authoritative_context_from_root(root)
    bounds = (
        box_checker._box_bounds(context.physical_energy_radius)
        if coordinate_bounds is None
        else coordinate_bounds
    )
    return _evaluate_context_batch(root, context, degrees, bounds)


def _evaluate_context_batch(
    root: object,
    context: object,
    high_degrees: object,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> tuple[object, object, tuple[Chapter6WLCP10CorrelatedBoxRow, ...]]:
    degrees = _validated_high_degrees(high_degrees)
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if not getattr(root, "converged", False):
        raise ValueError("the source root must be converged")
    started = time.perf_counter()
    cell = _evaluate_context_cell(context, coordinate_bounds)
    high_directions = _evaluate_high_direction_balls(root, degrees)
    rows = []
    for high_degree, (high_direction, high_input) in zip(
        degrees,
        high_directions,
    ):
        correlated = evaluate_chapter6_arb_p2468_correlated_high_cell(
            cell,
            high_direction_ball=high_direction,
        )
        upper = correlated.embedded_fourth_frobenius_upper
        target = context.mixed_fourth_tensor_target
        budget = bool(upper < target)
        rows.append(
            Chapter6WLCP10CorrelatedBoxRow(
                high_degree=high_degree,
                precision_bits=(
                    center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                ),
                base_direction_count=context.frame.component_count,
                correlated_direction_count=correlated.direction_count,
                spectral_gap_lower=cell.spectral_gap_lower,
                p10_correlated_frobenius_upper=upper,
                maximum_directional_response_upper=(
                    correlated.maximum_directional_response_upper
                ),
                mixed_fourth_target=target,
                target_margin_factor=float(target / upper),
                elapsed_seconds=time.perf_counter() - started,
                arb_backend_available=True,
                authoritative_source_evaluated=True,
                p2468_base_cell_enclosed=cell.closed,
                correlated_common_paths_enclosed=(
                    cell.correlated_common_paths_enclosed
                ),
                p10_direction_input_enclosed=high_input,
                p10_correlated_one_high_tensor_enclosed=correlated.closed,
                p10_source_adjacent_budget_positive=budget,
                finite_angular_projection_only=True,
                omitted_high_coupling_enclosed=False,
                p10_full_p2468_ball_enclosed=False,
                fixed_mass_tensor_certified=False,
                continuum_source_enclosed=False,
                continuum_coercivity=False,
                status=(
                    "closed" if correlated.closed and budget else "open"
                ),
            )
        )
    return context, cell, tuple(rows)


def _evaluate_context_cell(
    context: object,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> object:
    cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=coordinate_bounds,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=(
            box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS
        ),
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=200,
        exact_infinite_length=False,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    return cell


def _evaluate_high_direction_balls(
    root: object,
    high_degrees: object,
) -> tuple[tuple[object, bool], ...]:
    degrees = _validated_high_degrees(high_degrees)
    source_basis = root.result.state.basis
    high_gaunt_matrices = _restricted_high_gaunt_matrices(
        source_basis,
        degrees,
    )
    density = float(root.result.state.target_molecular_density)
    excluded = float(center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    directions = []
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        for high_degree, gaunt in zip(degrees, high_gaunt_matrices):
            weight = float(
                2.0
                * excluded
                * density
                * (
                    -chapter6_onsager_even_eigenvalue_closed_form(
                        high_degree
                    )
                )
            )
            high_direction = (
                _arb_matrix_from_binary64(gaunt, arb_mat)
                * (-chapter6_enclose_binary64(weight).sqrt())
            )
            high_input = bool(
                all(
                    high_direction[row, column].is_finite()
                    for row in range(high_direction.nrows())
                    for column in range(high_direction.ncols())
                )
            )
            directions.append((high_direction, high_input))
    finally:
        ctx.prec = previous
    return tuple(directions)


def _p2468_cubic_direction_groups(
    frame: object,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Partition the exact cubic frame by absence or presence of P8."""

    try:
        directions = tuple(frame.directions)
        component_count = int(frame.component_count)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("frame must provide cubic directions") from error
    groups = (
        tuple(
            index
            for index, direction in enumerate(directions)
            if direction[-1] == 0
        ),
        tuple(
            index
            for index, direction in enumerate(directions)
            if direction[-1] != 0
        ),
    )
    flattened = tuple(index for group in groups for index in group)
    if (
        len(directions) != component_count
        or any(not group for group in groups)
        or sorted(flattened) != list(range(component_count))
        or len(flattened) != len(set(flattened))
    ):
        raise ValueError("the P8 direction groups must partition the cubic frame")
    return groups


def _p2468_cubic_support_direction_groups(
    frame: object,
) -> tuple[tuple[int, ...], ...]:
    """Partition cubic paths by P8 activity and coordinate support size."""

    try:
        directions = tuple(frame.directions)
        component_count = int(frame.component_count)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("frame must provide cubic directions") from error
    signatures = (
        (False, 1),
        (False, 2),
        (False, 3),
        (True, 1),
        (True, 2),
        (True, 3),
    )
    groups = tuple(
        tuple(
            index
            for index, direction in enumerate(directions)
            if (
                bool(direction[-1] != 0),
                sum(value != 0 for value in direction),
            )
            == signature
        )
        for signature in signatures
    )
    flattened = tuple(index for group in groups for index in group)
    if (
        len(directions) != component_count
        or any(not group for group in groups)
        or sorted(flattened) != list(range(component_count))
        or len(flattened) != len(set(flattened))
    ):
        raise ValueError(
            "the P8/support groups must partition the cubic frame"
        )
    return groups


def _validated_cubic_direction_groups(
    values: object,
    component_count: int,
) -> tuple[tuple[int, ...], ...]:
    try:
        raw_groups = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("direction groups must be a sequence") from error
    groups = []
    for raw_group in raw_groups:
        try:
            raw_indices = tuple(raw_group)
        except TypeError as error:
            raise TypeError(
                "each direction group must be a sequence"
            ) from error
        if any(
            isinstance(index, bool) or not isinstance(index, Integral)
            for index in raw_indices
        ):
            raise TypeError(
                "direction groups must contain integer frame indices"
            )
        groups.append(tuple(int(index) for index in raw_indices))
    result = tuple(groups)
    flattened = tuple(index for group in result for index in group)
    if (
        any(not group for group in result)
        or sorted(flattened) != list(range(component_count))
        or len(flattened) != len(set(flattened))
    ):
        raise ValueError(
            "direction groups must partition the cubic frame exactly"
        )
    return result


def _evaluate_context_hull_batch(
    root: object,
    context: object,
    high_degrees: object,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> tuple[object, object, tuple[Chapter6WLCP10CorrelatedBoxRow, ...]]:
    """Enclose cubic common paths through P8-free and P8-active hulls."""

    frame = chapter6_p2468_anchored_cubic_frame()
    return _evaluate_context_grouped_hull_batch(
        root,
        context,
        high_degrees,
        coordinate_bounds,
        direction_groups=_p2468_cubic_direction_groups(frame),
    )


def _evaluate_context_support_hull_batch(
    root: object,
    context: object,
    high_degrees: object,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> tuple[object, object, tuple[Chapter6WLCP10CorrelatedBoxRow, ...]]:
    """Enclose cubic paths through P8-activity and support-size hulls."""

    frame = chapter6_p2468_anchored_cubic_frame()
    return _evaluate_context_grouped_hull_batch(
        root,
        context,
        high_degrees,
        coordinate_bounds,
        direction_groups=_p2468_cubic_support_direction_groups(frame),
    )


def _evaluate_context_grouped_hull_batch(
    root: object,
    context: object,
    high_degrees: object,
    coordinate_bounds: tuple[tuple[float, float], ...],
    *,
    direction_groups: object,
) -> tuple[object, object, tuple[Chapter6WLCP10CorrelatedBoxRow, ...]]:
    """Enclose cubic paths through an exact partition of frame directions."""

    degrees = _validated_high_degrees(high_degrees)
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if not getattr(root, "converged", False):
        raise ValueError("the source root must be converged")
    started = time.perf_counter()
    cell = _evaluate_context_cell(context, coordinate_bounds)
    frame = chapter6_p2468_anchored_cubic_frame()
    families = cell.correlated_common_generator_block_families
    if len(families) != frame.component_count:
        raise RuntimeError("the correlated common paths must match the cubic frame")
    groups = _validated_cubic_direction_groups(
        direction_groups,
        frame.component_count,
    )
    grouped_hulls = tuple(
        (
            group,
            *_arb_coefficient_block_family_hull(
                tuple(families[index] for index in group)
            ),
        )
        for group in groups
    )
    high_directions = _evaluate_high_direction_balls(root, degrees)
    rows = []
    for high_degree, (high_direction, high_input) in zip(
        degrees,
        high_directions,
    ):
        directional_uppers: list[float | None] = [
            None
        ] * frame.component_count
        every_hull_enclosed = True
        every_jet_enclosed = True
        for group, hull, inputs_enclosed, hull_finite, _ in grouped_hulls:
            jet = evaluate_chapter6_arb_correlated_one_high_jet(
                generator_coefficient_blocks=hull,
                high_direction_ball=high_direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                precision_bits=(
                    center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                ),
            )
            directional_upper = math.nextafter(
                float(
                    abs(
                        jet.normalized_one_high_third_derivative_ball
                    ).upper()
                ),
                math.inf,
            )
            every_hull_enclosed = bool(
                every_hull_enclosed and inputs_enclosed and hull_finite
            )
            every_jet_enclosed = bool(every_jet_enclosed and jet.closed)
            for index in group:
                directional_uppers[index] = directional_upper
        if any(value is None for value in directional_uppers):
            raise RuntimeError(
                "every cubic direction must receive a grouped hull bound"
            )
        directional_bounds = tuple(
            float(value) for value in directional_uppers
        )
        cubic = evaluate_chapter6_arb_cubic_magnitude_frobenius_upper(
            directional_bounds,
            frame=frame,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        )
        upper = math.nextafter(2.0 * cubic, math.inf)
        target = context.mixed_fourth_tensor_target
        tensor_enclosed = bool(
            cell.closed
            and cell.correlated_common_paths_enclosed
            and every_hull_enclosed
            and high_input
            and every_jet_enclosed
            and math.isfinite(upper)
        )
        budget = bool(tensor_enclosed and upper < target)
        rows.append(
            Chapter6WLCP10CorrelatedBoxRow(
                high_degree=high_degree,
                precision_bits=(
                    center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                ),
                base_direction_count=context.frame.component_count,
                correlated_direction_count=frame.component_count,
                spectral_gap_lower=cell.spectral_gap_lower,
                p10_correlated_frobenius_upper=upper,
                maximum_directional_response_upper=max(
                    directional_bounds
                ),
                mixed_fourth_target=target,
                target_margin_factor=float(target / upper),
                elapsed_seconds=time.perf_counter() - started,
                arb_backend_available=True,
                authoritative_source_evaluated=True,
                p2468_base_cell_enclosed=cell.closed,
                correlated_common_paths_enclosed=bool(
                    cell.correlated_common_paths_enclosed
                    and every_hull_enclosed
                ),
                p10_direction_input_enclosed=high_input,
                p10_correlated_one_high_tensor_enclosed=tensor_enclosed,
                p10_source_adjacent_budget_positive=budget,
                finite_angular_projection_only=True,
                omitted_high_coupling_enclosed=False,
                p10_full_p2468_ball_enclosed=False,
                fixed_mass_tensor_certified=False,
                continuum_source_enclosed=False,
                continuum_coercivity=False,
                status="closed" if budget else "open",
            )
        )
    return context, cell, tuple(rows)


def _evaluate_full_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10CorrelatedBoxRow:
    return _evaluate_full_rows((high_degree,))[0]


def _evaluate_smoke_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10CorrelatedBoxRow:
    high_degree = _validated_high_degrees((high_degree,))[0]
    upper = 1200.0
    target = 2701.73608171408
    return Chapter6WLCP10CorrelatedBoxRow(
        high_degree=high_degree,
        precision_bits=128,
        base_direction_count=35,
        correlated_direction_count=20,
        spectral_gap_lower=0.199941992450403,
        p10_correlated_frobenius_upper=upper,
        maximum_directional_response_upper=800.0,
        mixed_fourth_target=target,
        target_margin_factor=target / upper,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_base_cell_enclosed=True,
        correlated_common_paths_enclosed=True,
        p10_direction_input_enclosed=True,
        p10_correlated_one_high_tensor_enclosed=True,
        p10_source_adjacent_budget_positive=True,
        finite_angular_projection_only=True,
        omitted_high_coupling_enclosed=False,
        p10_full_p2468_ball_enclosed=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10CorrelatedBoxRow,
    *,
    expected_full: bool,
    expected_high_degree: int = CHAPTER6_P10_DEGREE,
) -> str | None:
    finite = (
        row.spectral_gap_lower,
        row.p10_correlated_frobenius_upper,
        row.maximum_directional_response_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.high_degree == expected_high_degree
        and row.precision_bits == 128
        and row.base_direction_count == 35
        and row.correlated_direction_count == 20
        and all(math.isfinite(value) and value > 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.p2468_base_cell_enclosed
        and row.correlated_common_paths_enclosed
        and row.p10_direction_input_enclosed
        and row.p10_correlated_one_high_tensor_enclosed
    ):
        return "correlated_tensor"
    if not (
        row.p10_correlated_frobenius_upper < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.p10_source_adjacent_budget_positive
        and row.status == "closed"
    ):
        return "budget"
    if not (
        row.finite_angular_projection_only
        and not row.omitted_high_coupling_enclosed
        and not row.p10_full_p2468_ball_enclosed
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10CorrelatedBoxRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(arguments.high_degree)
        if full
        else _evaluate_smoke_row(arguments.high_degree)
    )
    failure = _failed_gate(
        row,
        expected_full=full,
        expected_high_degree=arguments.high_degree,
    )
    print(f"mode={arguments.mode}")
    print(f"high_degree={row.high_degree}")
    print(
        "correlated_high_frobenius_upper="
        f"{row.p10_correlated_frobenius_upper:.15g}"
    )
    print(
        "maximum_directional_response_upper="
        f"{row.maximum_directional_response_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "source_adjacent_high_budget_positive="
        f"{int(row.p10_source_adjacent_budget_positive)}"
    )
    print(
        "p10_full_p2468_ball_enclosed="
        f"{int(row.p10_full_p2468_ball_enclosed)}"
    )
    print(
        "omitted_high_coupling_enclosed="
        f"{int(row.omitted_high_coupling_enclosed)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print(
        "check=passed: source-adjacent correlated "
        f"P{row.high_degree} box enclosed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
