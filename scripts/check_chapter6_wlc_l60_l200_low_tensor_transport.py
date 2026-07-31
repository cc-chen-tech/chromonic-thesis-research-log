#!/usr/bin/env python3
"""Audit the localized L60-L200 low-tensor transport boundary."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

try:
    from scripts import check_chapter6_wlc_all_degree_c34_cover as cover_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
    from scripts import (
        check_chapter6_wlc_p2468_slice_response as slice_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c34_cover as cover_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_p2468_slice_response as slice_checker
    import check_chapter6_wlc_source_contraction as source_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_l60_l200_low_tensor_transport import (
    Chapter6WLCL60L200SourceIdentity,
    Chapter6WLCLowTensorTransportAssessment,
    evaluate_chapter6_wlc_l60_l200_source_identity,
    evaluate_chapter6_wlc_low_direction_block_envelope,
    evaluate_chapter6_wlc_low_tensor_transport_assessment,
)
from chromonic.chapter6_wlc_p2468_slice_response import (
    evaluate_chapter6_wlc_p2468_slice_response_bound,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_marked_departure_aggregate_mass_jet,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from chromonic.chapter6_wlc_source_tail import _axisymmetric_generator


CHAPTER6_TRANSPORT_WORKING_RADIUS = 0.0045
CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS = 0.04
CHAPTER6_TRANSPORT_COVER_SOURCE_ARTIFACT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "chapter6-all-degree-c34"
    / "chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz"
)
CHAPTER6_TRANSPORT_COVER_SOURCE_CERTIFICATE_ID = (
    "chapter6-all-degree-c34-cover-v3-prefix200-shared4-enriched"
)
CHAPTER6_TRANSPORT_COVER_SOURCE_COMPRESSED_SHA256 = (
    "ce14bccca77ea41f09015a38e38c7e85ee673f6545b1625a70c3e90f8a7c8b98"
)
CHAPTER6_TRANSPORT_COVER_SOURCE_UNCOMPRESSED_SHA256 = (
    "9f2e27f4f74f092249f7b6230d034412a5a4735789499bb94387b8f8021b731e"
)
CHAPTER6_TRANSPORT_COVER_ARTIFACT = (
    CHAPTER6_TRANSPORT_COVER_SOURCE_ARTIFACT.with_name(
        "chapter6_all_degree_c34_transport_replay_v4.jsonl.gz"
    )
)
CHAPTER6_TRANSPORT_COVER_CERTIFICATE_ID = (
    "chapter6-all-degree-c34-cover-v4-prefix200-shared4-replay"
)
CHAPTER6_TRANSPORT_COVER_SCHEMA_VERSION = 1
CHAPTER6_TRANSPORT_COVER_COMPRESSED_SHA256 = (
    "d1a4d42c6749d7205a6aa8f4834900ef763ff73dd58e56a34dbf3af5fbb12df4"
)
CHAPTER6_TRANSPORT_COVER_UNCOMPRESSED_SHA256 = (
    "3c6e732548195e9c5cd48c24b7ccdd6a9dbb1f3fac158bc6ba741c9be2230eec"
)


@dataclass(frozen=True)
class Chapter6WLCTransportCoverReplay:
    replayed_leaf_count: int
    minimum_spectral_gap_lower: float
    minimum_fixed_mass_spectral_gap_lower: float
    minimum_mass_susceptibility_lower: float
    maximum_generator_displacement_upper: float
    maximum_lambda_displacement_upper: float
    provenance_verified: bool
    exact_source_keys: bool
    run_fingerprint_verified: bool
    schema_version_verified: bool
    precision_bits_verified: bool


def _load_transport_cover_replay(
    path: Path,
    *,
    expected_compressed_sha256: str,
    expected_uncompressed_sha256: str,
    expected_run_fingerprint: str,
    expected_source_compressed_sha256: str,
    expected_source_uncompressed_sha256: str,
    source_tasks,
    high_degrees,
    gaunt_selection_limit: int,
    c3_target: float,
    c4_target: float,
) -> Chapter6WLCTransportCoverReplay:
    precision_bits = (
        cover_checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
    )
    records = cover_checker._load_frozen_replay_certificate(
        path,
        expected_compressed_sha256=expected_compressed_sha256,
        expected_uncompressed_sha256=expected_uncompressed_sha256,
        expected_certificate_id=CHAPTER6_TRANSPORT_COVER_CERTIFICATE_ID,
        expected_run_fingerprint=expected_run_fingerprint,
        expected_schema_version=CHAPTER6_TRANSPORT_COVER_SCHEMA_VERSION,
        expected_precision_bits=precision_bits,
    )
    expected_keys = {
        cover_checker._bounds_key(bounds) for _, _, bounds in source_tasks
    }
    if set(records) != expected_keys or len(records) != len(source_tasks):
        raise RuntimeError("frozen transport cover exact-key mismatch")
    retained = []
    for leaf_id, depth, bounds in source_tasks:
        record = records[cover_checker._bounds_key(bounds)]
        normalized_bounds = tuple(
            (float(lower), float(upper))
            for lower, upper in record.get("bounds", ())
        )
        multiplier_uppers = tuple(
            float(value)
            for value in record.get("c4_multiplier_coefficient_uppers", ())
        )
        enriched_values = (
            record.get("fixed_mass_spectral_gap_lower"),
            record.get("mass_susceptibility_lower"),
            record.get("generator_displacement_upper"),
            record.get("lambda_displacement_upper"),
        )
        if not (
            record.get("leaf_id") == leaf_id
            and record.get("depth") == depth
            and normalized_bounds == bounds
            and tuple(int(value) for value in record.get("high_degrees", ()))
            == tuple(int(value) for value in high_degrees)
            and int(record.get("gaunt_selection_limit", -1))
            == int(gaunt_selection_limit)
            and float(record.get("normalized_c3_target", math.nan))
            == float(c3_target)
            and float(record.get("normalized_c4_target", math.nan))
            == float(c4_target)
            and cover_checker._outcome_passes(record)
            and len(multiplier_uppers) == 4
            and all(
                value is not None
                and math.isfinite(float(value))
                and float(value) >= 0.0
                for value in enriched_values
            )
            and float(record["fixed_mass_spectral_gap_lower"]) > 0.0
            and float(record["mass_susceptibility_lower"]) > 0.0
            and record.get("source_certificate_id")
            == CHAPTER6_TRANSPORT_COVER_SOURCE_CERTIFICATE_ID
            and record.get("source_compressed_sha256")
            == expected_source_compressed_sha256
            and record.get("source_uncompressed_sha256")
            == expected_source_uncompressed_sha256
        ):
            raise RuntimeError("frozen transport cover configuration mismatch")
        retained.append(record)
    return Chapter6WLCTransportCoverReplay(
        replayed_leaf_count=len(retained),
        minimum_spectral_gap_lower=min(
            float(record["spectral_gap_lower"]) for record in retained
        ),
        minimum_fixed_mass_spectral_gap_lower=min(
            float(record["fixed_mass_spectral_gap_lower"])
            for record in retained
        ),
        minimum_mass_susceptibility_lower=min(
            float(record["mass_susceptibility_lower"])
            for record in retained
        ),
        maximum_generator_displacement_upper=max(
            float(record["generator_displacement_upper"])
            for record in retained
        ),
        maximum_lambda_displacement_upper=max(
            float(record["lambda_displacement_upper"])
            for record in retained
        ),
        provenance_verified=True,
        exact_source_keys=True,
        run_fingerprint_verified=True,
        schema_version_verified=True,
        precision_bits_verified=True,
    )


def _load_legacy_transport_cover(
    path: Path,
    *,
    expected_compressed_sha256: str,
    expected_uncompressed_sha256: str,
) -> dict[str, dict]:
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != expected_compressed_sha256:
        raise RuntimeError("legacy transport cover compressed SHA-256 mismatch")
    try:
        uncompressed = gzip.decompress(compressed)
    except OSError as error:
        raise RuntimeError("legacy transport cover gzip payload is invalid") from error
    if (
        hashlib.sha256(uncompressed).hexdigest()
        != expected_uncompressed_sha256
    ):
        raise RuntimeError(
            "legacy transport cover uncompressed SHA-256 mismatch"
        )
    records: dict[str, dict] = {}
    for raw_line in uncompressed.decode("utf-8").splitlines():
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        bounds_key = str(record.get("bounds_key", ""))
        if (
            record.get("certificate_id")
            != CHAPTER6_TRANSPORT_COVER_SOURCE_CERTIFICATE_ID
            or not bounds_key
            or bounds_key in records
        ):
            raise RuntimeError("legacy transport cover provenance mismatch")
        records[bounds_key] = record
    if not records:
        raise RuntimeError("legacy transport cover is empty")
    return records


def _build_transport_cover_replay_payload(
    *,
    source_path: Path,
    expected_source_compressed_sha256: str,
    expected_source_uncompressed_sha256: str,
    run_fingerprint: str,
    source_tasks,
    high_degrees,
    gaunt_selection_limit: int,
    c3_target: float,
    c4_target: float,
) -> bytes:
    records = _load_legacy_transport_cover(
        source_path,
        expected_compressed_sha256=expected_source_compressed_sha256,
        expected_uncompressed_sha256=expected_source_uncompressed_sha256,
    )
    expected_keys = {
        cover_checker._bounds_key(bounds) for _, _, bounds in source_tasks
    }
    if set(records) != expected_keys or len(records) != len(source_tasks):
        raise RuntimeError("legacy transport cover exact-key mismatch")
    migrated = []
    for leaf_id, depth, bounds in source_tasks:
        record = dict(records[cover_checker._bounds_key(bounds)])
        normalized_bounds = tuple(
            (float(lower), float(upper))
            for lower, upper in record.get("bounds", ())
        )
        enriched_values = (
            record.get("fixed_mass_spectral_gap_lower"),
            record.get("mass_susceptibility_lower"),
            record.get("generator_displacement_upper"),
            record.get("lambda_displacement_upper"),
        )
        if not (
            record.get("leaf_id") == leaf_id
            and record.get("depth") == depth
            and normalized_bounds == bounds
            and tuple(int(value) for value in record.get("high_degrees", ()))
            == tuple(int(value) for value in high_degrees)
            and int(record.get("gaunt_selection_limit", -1))
            == int(gaunt_selection_limit)
            and float(record.get("normalized_c3_target", math.nan))
            == float(c3_target)
            and float(record.get("normalized_c4_target", math.nan))
            == float(c4_target)
            and cover_checker._outcome_passes(record)
            and len(record.get("c4_multiplier_coefficient_uppers", ())) == 4
            and all(
                value is not None
                and math.isfinite(float(value))
                and float(value) >= 0.0
                for value in enriched_values
            )
            and float(record["fixed_mass_spectral_gap_lower"]) > 0.0
            and float(record["mass_susceptibility_lower"]) > 0.0
        ):
            raise RuntimeError("legacy transport cover configuration mismatch")
        record.update(
            certificate_id=CHAPTER6_TRANSPORT_COVER_CERTIFICATE_ID,
            run_fingerprint=run_fingerprint,
            checkpoint_schema_version=(
                CHAPTER6_TRANSPORT_COVER_SCHEMA_VERSION
            ),
            precision_bits=(
                cover_checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
            ),
            source_certificate_id=(
                CHAPTER6_TRANSPORT_COVER_SOURCE_CERTIFICATE_ID
            ),
            source_compressed_sha256=expected_source_compressed_sha256,
            source_uncompressed_sha256=expected_source_uncompressed_sha256,
        )
        migrated.append(record)
    uncompressed = b"".join(
        (
            json.dumps(record, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        for record in migrated
    )
    return gzip.compress(uncompressed, compresslevel=9, mtime=0)


@dataclass(frozen=True)
class Chapter6WLCL60L200LowTensorTransportRow:
    source_identity: Chapter6WLCL60L200SourceIdentity
    assessment: Chapter6WLCLowTensorTransportAssessment
    localized_spectral_gap_lower: float
    localized_quadratic_frobenius_upper: float
    generic_marked_c2_upper: float
    depth5_checkpoint_line_count: int
    depth5_unique_bounds_count: int
    depth5_retained_leaf_count: int
    depth5_failed_leaf_count: int
    cover_replayed_leaf_count: int
    symmetric_ball_first_failed_gate: str
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    cover_artifact_replayed: bool
    cover_provenance_verified: bool
    cover_exact_source_keys: bool
    cover_run_fingerprint_verified: bool
    cover_schema_version_verified: bool
    cover_precision_bits_verified: bool
    low_direction_envelope_enclosed: bool
    localized_l200_box_enclosed: bool
    symmetric_l200_ball_enclosed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _source_identity(low_root, high_root) -> Chapter6WLCL60L200SourceIdentity:
    low_state = low_root.result.state
    high_state = high_root.result.state
    return evaluate_chapter6_wlc_l60_l200_source_identity(
        low_maximum_degree=low_state.basis.maximum_degree,
        high_maximum_degree=high_state.basis.maximum_degree,
        low_molecular_density=low_state.target_molecular_density,
        high_molecular_density=high_state.target_molecular_density,
        low_lambda_effective=low_root.result.lambda_effective,
        high_lambda_effective=high_root.result.lambda_effective,
        low_field_coefficients=low_state.field_coefficients,
        high_field_coefficients=high_state.field_coefficients,
    )


def _transport_cover_contract(low_root, low_context):
    source_tasks, provenance = cover_checker._load_verified_depth5_leaf_tasks(
        artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT,
        quadratic_tensor_ceiling=low_context.quadratic_tensor_ceiling,
    )
    hull, c3_target, c4_target = cover_checker._hull_targets(
        low_root,
        low_context,
    )
    run_fingerprint = cover_checker._run_fingerprint(
        provenance=provenance,
        high_degrees=hull.high_degrees,
        c3_target=c3_target,
        c4_target=c4_target,
        source_signature=cover_checker._source_signature(low_root, low_context),
        hull_signature=cover_checker._hull_signature(hull),
    )
    return source_tasks, provenance, hull, c3_target, c4_target, run_fingerprint


def _high_angular_data(high_root):
    occupation = evaluate_chapter6_continuum_occupation_bound(
        high_root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        high_root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    state = high_root.result.state
    indices = (1, 2, 3, 4)
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in indices)
    weights = tuple(block.interaction_weights[index - 1] for index in indices)
    return state, occupation, gaunts, weights


def _evaluate_l200_box(
    *,
    coordinate_bounds,
    lambda_domain_radius: float,
    high_root,
    low_context,
    high_data,
):
    state, occupation, gaunts, weights = high_data
    return evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        activity_prefactor=low_context.activity_prefactor,
        target_molecular_density=state.target_molecular_density,
        coordinate_bounds=coordinate_bounds,
        lambda_predictor=high_root.result.lambda_effective,
        lambda_domain_radius=lambda_domain_radius,
        reference_spectral_gap=occupation.spectral_decay_rate,
        source_lambda=high_root.result.lambda_effective,
        affine_multiplier_slopes=low_context.affine_multiplier_slopes,
        multiplier_taylor=low_context.multiplier_taylor,
        frame=low_context.frame,
        length_cutoff=200,
        exact_infinite_length=False,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        common_derivative_order=2,
    )


def _quadratic_upper(cell) -> float:
    frame = chapter6_p2468_anchored_quadratic_frame()
    tensor = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(
            path.normalized_second_derivative_ball
            for path in cell.directional_jets
        ),
        frame=frame,
    )
    if not tensor.closed:
        raise RuntimeError("L200 quadratic tensor reconstruction did not close")
    return float(tensor.frobenius_norm_upper_bound)


def _generic_marked_c2_upper(
    *,
    low_root,
    cover,
    artifact,
) -> tuple[float, bool]:
    state = low_root.result.state
    extended_field = np.zeros(90)
    extended_field[: len(state.field_coefficients)] = state.field_coefficients
    basis, _ = _axisymmetric_generator(
        180,
        extended_field,
        state.propagator.persistence_length,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        low_root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    indices = (1, 2, 3, 4)
    envelope = evaluate_chapter6_wlc_low_direction_block_envelope(
        gaunt_matrices=tuple(basis.gaunt_tensors[index] for index in indices),
        interaction_weights=tuple(
            block.interaction_weights[index - 1] for index in indices
        ),
        direction_degrees=(2, 4, 6, 8),
        basis_degrees=basis.degrees,
        block_slices=(slice(0, 31), slice(31, 61), slice(61, 91)),
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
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
        low_root,
        projected_spectral_gap_lower=cover.minimum_spectral_gap_lower,
        generator_displacement_upper=(
            cover.maximum_generator_displacement_upper
        ),
        lambda_displacement_upper=cover.maximum_lambda_displacement_upper,
    )
    marked = evaluate_chapter6_arb_marked_departure_aggregate_mass_jet(
        base_comparison_matrix=base_comparison,
        direction_block_norm_matrix=envelope.block_operator_norm_upper,
        multiplier_coefficient_absolute_uppers=(
            artifact.maximum_multiplier_derivative_frobenius_upper
        ),
        endpoint_block_index=0,
        activity_prefactor=math.exp(
            -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    density_lower = math.nextafter(
        float(state.target_molecular_density),
        0.0,
    )
    c2 = math.nextafter(
        math.factorial(2)
        * marked.aggregate_coefficient_upper_bounds[2]
        / density_lower,
        math.inf,
    )
    closed = bool(
        envelope.closed
        and source_cross_closed
        and source_support_exhausted
        and marked.closed
    )
    return c2, closed


def _evaluate_full_row() -> Chapter6WLCL60L200LowTensorTransportRow:
    started = time.perf_counter()
    low_root = source_checker._authoritative_l60_root()
    high_root = sobolev_checker._solve_refined_root(200, None)
    identity = _source_identity(low_root, high_root)
    artifact = artifact_checker._evaluate_artifact_row()
    artifact_verified = bool(artifact_checker._failed_gate(artifact) is None)
    low_context = box_checker._authoritative_context_from_root(low_root)
    (
        source_tasks,
        _,
        hull,
        c3_target,
        c4_target,
        run_fingerprint,
    ) = _transport_cover_contract(low_root, low_context)
    cover = _load_transport_cover_replay(
        CHAPTER6_TRANSPORT_COVER_ARTIFACT,
        expected_compressed_sha256=(
            CHAPTER6_TRANSPORT_COVER_COMPRESSED_SHA256
        ),
        expected_uncompressed_sha256=(
            CHAPTER6_TRANSPORT_COVER_UNCOMPRESSED_SHA256
        ),
        expected_run_fingerprint=run_fingerprint,
        expected_source_compressed_sha256=(
            CHAPTER6_TRANSPORT_COVER_SOURCE_COMPRESSED_SHA256
        ),
        expected_source_uncompressed_sha256=(
            CHAPTER6_TRANSPORT_COVER_SOURCE_UNCOMPRESSED_SHA256
        ),
        source_tasks=source_tasks,
        high_degrees=hull.high_degrees,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        c3_target=c3_target,
        c4_target=c4_target,
    )
    cover_verified = bool(
        cover.replayed_leaf_count == 478
        and cover.provenance_verified
        and cover.exact_source_keys
        and cover.run_fingerprint_verified
        and cover.schema_version_verified
        and cover.precision_bits_verified
    )
    high_data = _high_angular_data(high_root)
    localized_cell = _evaluate_l200_box(
        coordinate_bounds=box_checker._box_bounds(
            CHAPTER6_TRANSPORT_WORKING_RADIUS
        ),
        lambda_domain_radius=(
            box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS
        ),
        high_root=high_root,
        low_context=low_context,
        high_data=high_data,
    )
    localized_upper = _quadratic_upper(localized_cell)

    symmetric_closed = False
    symmetric_failure = ""
    try:
        symmetric_cell = _evaluate_l200_box(
            coordinate_bounds=(
                (
                    -CHAPTER6_TRANSPORT_WORKING_RADIUS,
                    CHAPTER6_TRANSPORT_WORKING_RADIUS,
                ),
            )
            * 4,
            lambda_domain_radius=(
                CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
            ),
            high_root=high_root,
            low_context=low_context,
            high_data=high_data,
        )
        symmetric_closed = bool(symmetric_cell.closed)
        if not symmetric_closed:
            symmetric_failure = "symmetric_box_cell"
    except RuntimeError as error:
        message = str(error)
        symmetric_failure = (
            "susceptibility_positive"
            if "susceptibility contains zero" in message
            else "symmetric_box_runtime"
        )

    slice_row = slice_checker._evaluate_full_row()
    if slice_checker._failed_gate(slice_row, expected_full=True) is not None:
        raise RuntimeError("finite slice response prerequisite did not close")
    local_schur = evaluate_chapter6_wlc_p2468_slice_response_bound(
        center_low_response_bound=localized_upper,
        center_cubic_frobenius_upper=0.0,
        uniform_fourth_frobenius_upper=0.0,
        working_energy_radius=CHAPTER6_TRANSPORT_WORKING_RADIUS,
        certified_p2468_energy_radius=CHAPTER6_TRANSPORT_WORKING_RADIUS,
        high_response_bound=slice_row.high_response_bound,
        high_residual_bound=slice_row.source_energy_residual_bound,
    )
    generic_c2, envelope_closed = _generic_marked_c2_upper(
        low_root=low_root,
        cover=cover,
        artifact=artifact,
    )
    assessment = evaluate_chapter6_wlc_low_tensor_transport_assessment(
        source_identity=identity,
        localized_uniform_low_response_bound=localized_upper,
        maximum_permitted_low_response_bound=(
            local_schur.maximum_permitted_low_response_bound
        ),
        localized_schur_correction_bound=(
            local_schur.schur_energy_correction_bound
        ),
        working_energy_radius=CHAPTER6_TRANSPORT_WORKING_RADIUS,
        generic_marked_c2_upper=generic_c2,
        localized_box_enclosed=localized_cell.closed,
        symmetric_ball_enclosed=symmetric_closed,
        symmetric_ball_first_failed_gate=symmetric_failure,
    )
    return Chapter6WLCL60L200LowTensorTransportRow(
        source_identity=identity,
        assessment=assessment,
        localized_spectral_gap_lower=localized_cell.spectral_gap_lower,
        localized_quadratic_frobenius_upper=localized_upper,
        generic_marked_c2_upper=generic_c2,
        depth5_checkpoint_line_count=artifact.checkpoint_line_count,
        depth5_unique_bounds_count=artifact.unique_bounds_count,
        depth5_retained_leaf_count=artifact.retained_leaf_count,
        depth5_failed_leaf_count=artifact.failed_leaf_count,
        cover_replayed_leaf_count=cover.replayed_leaf_count,
        symmetric_ball_first_failed_gate=symmetric_failure,
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=artifact_verified,
        cover_artifact_replayed=cover_verified,
        cover_provenance_verified=cover.provenance_verified,
        cover_exact_source_keys=cover.exact_source_keys,
        cover_run_fingerprint_verified=cover.run_fingerprint_verified,
        cover_schema_version_verified=cover.schema_version_verified,
        cover_precision_bits_verified=cover.precision_bits_verified,
        low_direction_envelope_enclosed=envelope_closed,
        localized_l200_box_enclosed=localized_cell.closed,
        symmetric_l200_ball_enclosed=symmetric_closed,
        status="conditional_local_budget_boundary_recorded",
    )


def _evaluate_smoke_row() -> Chapter6WLCL60L200LowTensorTransportRow:
    low_field = np.linspace(-0.4, 0.2, 30)
    identity = evaluate_chapter6_wlc_l60_l200_source_identity(
        low_maximum_degree=60,
        high_maximum_degree=200,
        low_molecular_density=2.745984325468291,
        high_molecular_density=2.745984325468291,
        low_lambda_effective=1.8949782222625713,
        high_lambda_effective=1.8949782222625713,
        low_field_coefficients=low_field,
        high_field_coefficients=np.concatenate((low_field, np.zeros(70))),
    )
    assessment = evaluate_chapter6_wlc_low_tensor_transport_assessment(
        source_identity=identity,
        localized_uniform_low_response_bound=0.700919034715969,
        maximum_permitted_low_response_bound=0.8652202917242109,
        localized_schur_correction_bound=0.00408816184310913,
        working_energy_radius=CHAPTER6_TRANSPORT_WORKING_RADIUS,
        generic_marked_c2_upper=33.972,
        localized_box_enclosed=False,
        symmetric_ball_enclosed=False,
        symmetric_ball_first_failed_gate="not_evaluated",
    )
    return Chapter6WLCL60L200LowTensorTransportRow(
        source_identity=identity,
        assessment=assessment,
        localized_spectral_gap_lower=0.0,
        localized_quadratic_frobenius_upper=0.700919034715969,
        generic_marked_c2_upper=33.972,
        depth5_checkpoint_line_count=0,
        depth5_unique_bounds_count=0,
        depth5_retained_leaf_count=0,
        depth5_failed_leaf_count=0,
        cover_replayed_leaf_count=0,
        symmetric_ball_first_failed_gate="not_evaluated",
        elapsed_seconds=0.0,
        authoritative_source_evaluated=False,
        depth5_artifact_verified=False,
        cover_artifact_replayed=False,
        cover_provenance_verified=False,
        cover_exact_source_keys=False,
        cover_run_fingerprint_verified=False,
        cover_schema_version_verified=False,
        cover_precision_bits_verified=False,
        low_direction_envelope_enclosed=False,
        localized_l200_box_enclosed=False,
        symmetric_l200_ball_enclosed=False,
        status="smoke_structure_only",
    )


def _failed_gate(
    row: Chapter6WLCL60L200LowTensorTransportRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCL60L200LowTensorTransportRow):
        return "row_type"
    if not expected_full:
        if not (
            not row.authoritative_source_evaluated
            and row.source_identity.closed
            and row.depth5_checkpoint_line_count == 0
            and row.depth5_unique_bounds_count == 0
            and row.depth5_retained_leaf_count == 0
            and row.depth5_failed_leaf_count == 0
            and row.cover_replayed_leaf_count == 0
            and not row.depth5_artifact_verified
            and not row.cover_artifact_replayed
            and not row.cover_provenance_verified
            and not row.cover_exact_source_keys
            and not row.cover_run_fingerprint_verified
            and not row.cover_schema_version_verified
            and not row.cover_precision_bits_verified
            and not row.low_direction_envelope_enclosed
            and not row.localized_l200_box_enclosed
            and not row.symmetric_l200_ball_enclosed
            and row.assessment.audited
            and not row.assessment.preselected_box_response_certified
            and not row.assessment.conditional_scalar_schur_budget_verified
            and not row.assessment.componentwise_correction_localized
            and not row.assessment.localized_transport_certified
            and not row.assessment.finite_angular_transport_certified
            and not row.assessment.uniform_l200_low_block
            and not row.assessment.nonzero_high_base_transport
            and not row.assessment.nonzero_p10_base
            and not row.assessment.nonzero_p12_plus_base
            and not row.assessment.continuum_source
            and not row.assessment.continuum_coercivity
            and not row.assessment.full_sphere
            and row.status == "smoke_structure_only"
        ):
            return "smoke_boundary"
        return None
    if not (
        row.authoritative_source_evaluated
        and row.source_identity.closed
        and row.depth5_checkpoint_line_count
        == row.depth5_unique_bounds_count
        == 547
        and row.depth5_retained_leaf_count == 478
        and row.depth5_failed_leaf_count == 0
        and row.depth5_artifact_verified
        and row.cover_artifact_replayed
        and row.cover_replayed_leaf_count == 478
        and row.cover_provenance_verified
        and row.cover_exact_source_keys
        and row.cover_run_fingerprint_verified
        and row.cover_schema_version_verified
        and row.cover_precision_bits_verified
    ):
        return "provenance"
    if not row.assessment.audited:
        return "assessment"
    if not (
        math.isfinite(row.localized_spectral_gap_lower)
        and row.localized_spectral_gap_lower > 0.0
        and math.isfinite(row.localized_quadratic_frobenius_upper)
        and row.localized_quadratic_frobenius_upper
        == row.assessment.localized_uniform_low_response_bound
        and math.isfinite(row.generic_marked_c2_upper)
        and row.generic_marked_c2_upper
        == row.assessment.generic_marked_c2_upper
        and row.low_direction_envelope_enclosed
        and row.localized_l200_box_enclosed
        and row.assessment.preselected_box_response_certified
        and row.assessment.conditional_scalar_schur_budget_verified
        and not row.assessment.componentwise_correction_localized
        and not row.assessment.localized_transport_certified
    ):
        return "conditional_local_budget"
    if not (
        not row.symmetric_l200_ball_enclosed
        and not row.assessment.symmetric_ball_enclosed
        and row.symmetric_ball_first_failed_gate
        == row.assessment.symmetric_ball_first_failed_gate
        == "susceptibility_positive"
        and not row.assessment.generic_marked_budget_verified
        and not row.assessment.finite_angular_transport_certified
        and not row.assessment.uniform_l200_low_block
        and not row.assessment.nonzero_high_base_transport
        and not row.assessment.nonzero_p10_base
        and not row.assessment.nonzero_p12_plus_base
        and not row.assessment.continuum_source
        and not row.assessment.continuum_coercivity
        and not row.assessment.full_sphere
        and row.status == "conditional_local_budget_boundary_recorded"
    ):
        return "claim_boundary"
    return None


def _print_row(row: Chapter6WLCL60L200LowTensorTransportRow) -> None:
    print(
        "authoritative_source_evaluated="
        f"{int(row.authoritative_source_evaluated)}"
    )
    print(
        "source_identity_closed="
        f"{int(row.source_identity.closed)}"
    )
    print(f"cover_replayed_leaf_count={row.cover_replayed_leaf_count}")
    print(
        "cover_provenance_verified="
        f"{int(row.cover_provenance_verified)}"
    )
    print(f"cover_exact_source_keys={int(row.cover_exact_source_keys)}")
    print(
        "cover_run_fingerprint_verified="
        f"{int(row.cover_run_fingerprint_verified)}"
    )
    print(
        "cover_schema_version_verified="
        f"{int(row.cover_schema_version_verified)}"
    )
    print(
        "cover_precision_bits_verified="
        f"{int(row.cover_precision_bits_verified)}"
    )
    print(
        "localized_quadratic_frobenius_upper="
        f"{row.localized_quadratic_frobenius_upper:.15g}"
    )
    print(
        "maximum_permitted_low_response_bound="
        f"{row.assessment.maximum_permitted_low_response_bound:.15g}"
    )
    print(
        "localized_schur_correction_bound="
        f"{row.assessment.localized_schur_correction_bound:.15g}"
    )
    print(f"generic_marked_c2_upper={row.generic_marked_c2_upper:.15g}")
    print(
        "preselected_box_response_certified="
        f"{int(row.assessment.preselected_box_response_certified)}"
    )
    print(
        "conditional_scalar_schur_budget_verified="
        f"{int(row.assessment.conditional_scalar_schur_budget_verified)}"
    )
    print(
        "componentwise_correction_localized="
        f"{int(row.assessment.componentwise_correction_localized)}"
    )
    print(
        "localized_transport_certified="
        f"{int(row.assessment.localized_transport_certified)}"
    )
    print(
        "symmetric_ball_enclosed="
        f"{int(row.assessment.symmetric_ball_enclosed)}"
    )
    print(
        "symmetric_ball_first_failed_gate="
        f"{row.assessment.symmetric_ball_first_failed_gate}"
    )
    print(
        "finite_angular_transport_certified="
        f"{int(row.assessment.finite_angular_transport_certified)}"
    )
    print(
        "uniform_l200_low_block="
        f"{int(row.assessment.uniform_l200_low_block)}"
    )
    print(
        "nonzero_high_base_transport="
        f"{int(row.assessment.nonzero_high_base_transport)}"
    )
    print(f"nonzero_p10_base={int(row.assessment.nonzero_p10_base)}")
    print(
        "nonzero_p12_plus_base="
        f"{int(row.assessment.nonzero_p12_plus_base)}"
    )
    print(f"continuum_source={int(row.assessment.continuum_source)}")
    print(
        "continuum_coercivity="
        f"{int(row.assessment.continuum_coercivity)}"
    )
    print(f"full_sphere={int(row.assessment.full_sphere)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCL60L200LowTensorTransportRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row() if full else _evaluate_smoke_row()
        )
    except (
        ArithmeticError,
        RuntimeError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=authoritative_evaluation")
        print("check=failed: L60-L200 transport boundary was not evaluated")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    _print_row(row)
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: L60-L200 transport boundary was inconsistent")
        return 1
    if full:
        print("check=passed: conditional L200 local budget boundary recorded")
    else:
        print("check=passed: smoke structure only; no certificate evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
