#!/usr/bin/env python3
"""Transfer retained response blocks with direct mixed source tensors."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_correlated_source_response import (
    certify_chapter5_wlc_correlated_source_tensor_block,
)
from chromonic.chapter5_wlc_exact_full_sphere import (
    evaluate_chapter5_wlc_exact_axial_source_directions,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_axis_pair_quadratic_frame,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_quadratic_tensor,
)

try:
    from scripts.check_chapter5_wlc_exact_source_generator_transfer import (
        _evaluate_authoritative_transfer as _evaluate_generator_transfer,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_exact_source_generator_transfer import (
        _evaluate_authoritative_transfer as _evaluate_generator_transfer,
    )


CHAPTER5_CORRELATED_SOURCE_DEGREES = tuple(range(2, 25, 2))
CHAPTER5_CORRELATED_SOURCE_LOW_MAXIMUM_DEGREE = 8
CHAPTER5_CORRELATED_SOURCE_PRECISION_BITS = 128
CHAPTER5_CORRELATED_RESPONSE_SIGNED_ORDERS = tuple(range(-12, 13))


@dataclass(frozen=True)
class Chapter5WLCCorrelatedSourceResponseResult:
    """Direct mixed-tensor transfer for every retained signed-order block."""

    source_transfer: Any
    exact_source_directions_by_block: tuple[Any, ...]
    mixed_tensors_by_block: tuple[tuple[Any, ...], ...]
    block_certificates: tuple[Any, ...]
    retained_separation_lower_bound: float


def _common_generator_block_families(
    *,
    source: Any,
    generator_tube: Any,
    block: Any,
    precision_bits: int,
) -> tuple[Any, ...]:
    """Rebuild the common test paths used by one interval response block."""

    retained = np.asarray(block.restricted_basis_indices, dtype=int)
    generator = source.exact_operator.generator_midpoint[
        np.ix_(retained, retained)
    ]
    generator_errors = generator_tube.generator_absolute_error_bounds[
        np.ix_(retained, retained)
    ]
    field_indices = np.asarray(block.field_indices, dtype=int)
    weights = source.exact_operator.interaction_weight_midpoints[
        field_indices
    ]
    gaunts = tuple(
        source.exact_gaunt_atlas.midpoint_tensors[index + 1][
            np.ix_(retained, retained)
        ]
        for index in field_indices
    )
    frame = chapter6_axis_pair_quadratic_frame(len(field_indices))
    if tuple(block.direction_vectors) != frame.directions:
        raise ValueError(
            "response direction design does not match the exact quadratic frame"
        )
    if len(block.directional_jets) != frame.component_count:
        raise ValueError(
            "response block does not contain every quadratic-frame jet"
        )

    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision_bits
        generator_ball = _arb_matrix_from_binary64(
            generator,
            arb_mat,
            generator_errors,
        )
        gaunt_balls = tuple(
            _arb_matrix_from_binary64(matrix, arb_mat)
            for matrix in gaunts
        )
        weight_balls = tuple(
            chapter6_enclose_binary64(float(weight))
            for weight in weights
        )
        families = []
        for direction, jet in zip(
            frame.directions,
            block.directional_jets,
        ):
            if not jet.closed:
                raise ValueError("every common multiplier jet must be closed")
            raw_coordinates = tuple(arb(int(value)) for value in direction)
            norm = sum(
                (value * value for value in raw_coordinates),
                arb(0),
            ).sqrt()
            coordinates = tuple(value / norm for value in raw_coordinates)
            direction_ball = arb_mat(len(retained), len(retained))
            for coordinate, weight, gaunt in zip(
                coordinates,
                weight_balls,
                gaunt_balls,
            ):
                direction_ball += gaunt * (-coordinate * weight.sqrt())

            blocks = []
            for order in range(3):
                coefficient = arb_mat(len(retained), len(retained))
                source_matrix = (
                    generator_ball
                    if order == 0
                    else (direction_ball if order == 1 else None)
                )
                if source_matrix is not None:
                    for row in range(len(retained)):
                        for column in range(len(retained)):
                            coefficient[row, column] = source_matrix[
                                row,
                                column,
                            ]
                multiplier = jet.multiplier_coefficient_balls[order]
                for diagonal in range(len(retained)):
                    coefficient[diagonal, diagonal] -= multiplier
                blocks.append(coefficient)
            families.append(tuple(blocks))
    finally:
        ctx.prec = previous_precision
    return tuple(families)


def _evaluate_authoritative_transfer(
) -> Chapter5WLCCorrelatedSourceResponseResult:
    source_transfer = _evaluate_generator_transfer()
    source = source_transfer.source
    generator_tube = source_transfer.generator_tube
    interval_atlas = source_transfer.interval_response_atlas
    source_proof = source_transfer.source_proof
    center_atlas = source.atlas
    if tuple(interval_atlas.signed_orders) != (
        CHAPTER5_CORRELATED_RESPONSE_SIGNED_ORDERS
    ):
        raise ValueError(
            "interval response atlas must contain every signed order"
        )
    if tuple(center_atlas.signed_orders) != (
        CHAPTER5_CORRELATED_RESPONSE_SIGNED_ORDERS
    ):
        raise ValueError(
            "center response atlas must contain every signed order"
        )
    interval_orders = tuple(
        int(block.signed_order)
        for block in interval_atlas.response_blocks
    )
    center_orders = tuple(
        int(certificate.signed_order)
        for certificate in center_atlas.curvature_certificates
    )
    if not (
        interval_orders
        == center_orders
        == CHAPTER5_CORRELATED_RESPONSE_SIGNED_ORDERS
    ):
        raise ValueError(
            "response blocks and center curvature certificates must align"
        )

    exact_directions_by_block = []
    tensors_by_block = []
    block_certificates = []
    for interval_block, center_curvature in zip(
        interval_atlas.response_blocks,
        center_atlas.curvature_certificates,
    ):
        if not interval_block.closed:
            raise ValueError(
                "interval response block must enclose every common path"
            )
        retained = np.asarray(
            interval_block.restricted_basis_indices,
            dtype=int,
        )
        source_directions = (
            evaluate_chapter5_wlc_exact_axial_source_directions(
                mode_degrees=(
                    source.exact_gaunt_atlas.mode_degrees[retained]
                ),
                mode_orders=(
                    source.exact_gaunt_atlas.mode_orders[retained]
                ),
                source_degrees=CHAPTER5_CORRELATED_SOURCE_DEGREES,
                molecular_density=source.molecular_density,
                precision_bits=CHAPTER5_CORRELATED_SOURCE_PRECISION_BITS,
                input_ulps=1,
            )
        )
        families = _common_generator_block_families(
            source=source,
            generator_tube=generator_tube,
            block=interval_block,
            precision_bits=CHAPTER5_CORRELATED_SOURCE_PRECISION_BITS,
        )
        frame = chapter6_axis_pair_quadratic_frame(
            len(interval_block.field_indices)
        )
        spectral_gap = math.nextafter(
            min(
                jet.spectral_gap_lower
                for jet in interval_block.directional_jets
            ),
            -math.inf,
        )
        arb, arb_mat, ctx = _load_flint()
        previous_precision = ctx.prec
        try:
            ctx.prec = CHAPTER5_CORRELATED_SOURCE_PRECISION_BITS
            activity_ball = chapter6_enclose_binary64(
                source.activity_prefactor
            )
            density_ball = chapter6_enclose_binary64(
                source.molecular_density
            )
            mixed_tensors = []
            for direction_matrix, weight in zip(
                source_directions.midpoint_matrices,
                source_directions.interaction_weight_midpoints,
            ):
                high_direction = _arb_matrix_from_binary64(
                    direction_matrix,
                    arb_mat,
                ) * (
                    -chapter6_enclose_binary64(float(weight)).sqrt()
                )
                mixed_tensors.append(
                    evaluate_chapter6_arb_correlated_one_high_quadratic_tensor(
                        common_generator_block_families=families,
                        high_direction_ball=high_direction,
                        activity_ball=activity_ball,
                        molecular_density_ball=density_ball,
                        spectral_gap_lower=spectral_gap,
                        frame=frame,
                        precision_bits=(
                            CHAPTER5_CORRELATED_SOURCE_PRECISION_BITS
                        ),
                    )
                )
        finally:
            ctx.prec = previous_precision
        tensor_tuple = tuple(mixed_tensors)
        tensor_norms = tuple(
            tensor.tensor.frobenius_norm_upper_bound
            for tensor in tensor_tuple
        )
        low_count = (
            source_directions.source_degrees.index(
                CHAPTER5_CORRELATED_SOURCE_LOW_MAXIMUM_DEGREE
            )
            + 1
        )
        low_norm = math.nextafter(
            math.sqrt(
                math.fsum(value * value for value in tensor_norms[:low_count])
            ),
            math.inf,
        )
        high_norm = math.nextafter(
            math.sqrt(
                math.fsum(value * value for value in tensor_norms[low_count:])
            ),
            math.inf,
        )
        block_certificate = (
            certify_chapter5_wlc_correlated_source_tensor_block(
                signed_order=interval_block.signed_order,
                center_separation_lower_bound=(
                    center_curvature.rotation_reduced_curvature_lower_bound
                ),
                low_source_tensor_norm_upper=low_norm,
                high_source_tensor_norm_upper=high_norm,
                low_energy_radius=source_proof.source_low_radius,
                high_energy_radius=source_proof.source_high_radius,
                every_mixed_tensor_enclosed=bool(
                    source_directions.closed
                    and all(tensor.closed for tensor in tensor_tuple)
                ),
            )
        )
        exact_directions_by_block.append(source_directions)
        tensors_by_block.append(tensor_tuple)
        block_certificates.append(block_certificate)

    retained_lower = math.nextafter(
        min(
            certificate.transferred_separation_lower_bound
            for certificate in block_certificates
        ),
        -math.inf,
    )
    return Chapter5WLCCorrelatedSourceResponseResult(
        source_transfer=source_transfer,
        exact_source_directions_by_block=tuple(
            exact_directions_by_block
        ),
        mixed_tensors_by_block=tuple(tensors_by_block),
        block_certificates=tuple(block_certificates),
        retained_separation_lower_bound=retained_lower,
    )


def _first_failed_gate(
    result: Chapter5WLCCorrelatedSourceResponseResult,
) -> str | None:
    source_transfer = result.source_transfer
    if not (
        source_transfer.generator_tube.closed
        and source_transfer.source_proof.continuum_source_enclosed
    ):
        return "source_generator_tube"
    block_count = len(result.block_certificates)
    signed_orders = tuple(
        int(certificate.signed_order)
        for certificate in result.block_certificates
    )
    if not (
        block_count
        == len(result.exact_source_directions_by_block)
        == len(result.mixed_tensors_by_block)
        == len(CHAPTER5_CORRELATED_RESPONSE_SIGNED_ORDERS)
        and signed_orders == CHAPTER5_CORRELATED_RESPONSE_SIGNED_ORDERS
        and all(
            directions.closed
            and directions.target_maximum_degree == 12
            and directions.source_degrees
            == CHAPTER5_CORRELATED_SOURCE_DEGREES
            and directions.precision_bits
            == CHAPTER5_CORRELATED_SOURCE_PRECISION_BITS
            and directions.input_ulps == 1
            for directions in result.exact_source_directions_by_block
        )
        and all(
            len(tensors) == len(CHAPTER5_CORRELATED_SOURCE_DEGREES)
            and all(tensor.closed for tensor in tensors)
            for tensors in result.mixed_tensors_by_block
        )
    ):
        return "mixed_source_tensors"
    certificate_lower = min(
        certificate.transferred_separation_lower_bound
        for certificate in result.block_certificates
    )
    if not (
        all(
            certificate.closed
            for certificate in result.block_certificates
        )
        and math.isfinite(result.retained_separation_lower_bound)
        and result.retained_separation_lower_bound > 0.0
        and result.retained_separation_lower_bound <= certificate_lower
    ):
        return "retained_response_transfer"
    if any(
        certificate.continuum_high_tail_enclosed
        or certificate.continuum_coercivity
        for certificate in result.block_certificates
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    result_evaluator: Callable[
        [], Chapter5WLCCorrelatedSourceResponseResult
    ] = _evaluate_authoritative_transfer,
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        result = result_evaluator()
        failed_gate = _first_failed_gate(result)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=correlated_source_tensor_evaluation")
        print("check=failed: correlated source-tensor transfer unavailable")
        return 1
    if failed_gate is not None:
        print(f"first_failed_gate={failed_gate}")
        print("check=failed: correlated source-tensor transfer invalid")
        return 1

    for certificate in result.block_certificates:
        print(
            f"m={certificate.signed_order:+d} "
            f"low_tensor={certificate.low_source_tensor_norm_upper:.12g} "
            f"high_tensor={certificate.high_source_tensor_norm_upper:.12g} "
            "response_variation="
            f"{certificate.response_variation_upper_bound:.12g} "
            "transferred_separation="
            f"{certificate.transferred_separation_lower_bound:.12g} "
            f"closed={str(certificate.closed).lower()}"
        )
    print(
        "retained_separation_lower_bound="
        f"{result.retained_separation_lower_bound:.12g}"
    )
    print("retained_correlated_source_response_transferred=true")
    print("retained_goldstone_leading_mode_identified=false")
    print("continuum_high_tail_enclosed=false")
    print("continuum_goldstone_quotient=false")
    print("continuum_coercivity=false")
    print(
        "check=passed: direct mixed-tensor exact-source retained-response "
        "transfer certified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
