#!/usr/bin/env python3
"""Build and replay the Chapter 6 finite-band source response artifact."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import (
        check_chapter6_wlc_fixed_mass_one_high_transport
        as exterior_checker,
    )
    from scripts import (
        check_chapter6_wlc_l60_l200_low_tensor_transport
        as transport_checker,
    )
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_fixed_mass_one_high_transport as exterior_checker
    import check_chapter6_wlc_l60_l200_low_tensor_transport as transport_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_source_contraction as source_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _outward_float_upper,
)
from chromonic.chapter6_wlc_arb_matrix_direction import (
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_first_response,
)
from chromonic.chapter6_wlc_finite_band_source_response import (
    CHAPTER6_FINITE_BAND_DEGREES,
    Chapter6WLCFiniteBandModalResponse,
    Chapter6WLCFiniteBandSourceResponse,
    evaluate_chapter6_fixed_mass_response_psd_theorem,
    evaluate_chapter6_wlc_finite_band_source_response,
)
from chromonic.chapter6_wlc_source_contract import chapter6_wlc_state_fingerprint


_ROOT = Path(__file__).resolve().parents[1]
CHAPTER6_FINITE_BAND_CERTIFICATE_ID = (
    "chapter6-finite-band-source-response-v1-l200-small-box"
)
CHAPTER6_FINITE_BAND_PRECISION_BITS = 128
CHAPTER6_FINITE_BAND_LENGTH_CUTOFF = 200
CHAPTER6_FINITE_BAND_LOW_DIRECTION_INDICES = (0, 1, 2, 6)
CHAPTER6_FIXED_MASS_RESPONSE_PSD_THEOREM_ID = (
    "fixed-density-covariance-schur-complement-v1"
)
CHAPTER6_FINITE_BAND_CHECKPOINT = str(
    _ROOT / "tmp" / "chapter6_finite_band_source_v1.jsonl"
)
CHAPTER6_FINITE_BAND_ARTIFACT = str(
    _ROOT
    / "data"
    / "processed"
    / "chapter6-finite-band-source"
    / "chapter6_finite_band_source_v1.jsonl.gz"
)
CHAPTER6_FINITE_BAND_TAYLOR_ARTIFACT = str(
    _ROOT
    / "data"
    / "processed"
    / "chapter6-finite-band-source"
    / "chapter6_finite_band_cross_taylor_v2.jsonl.gz"
)
CHAPTER6_FINITE_BAND_EXPECTED_CANONICAL_SHA256 = (
    "1654f1c50253f089f5609942be7032d4611b327acd5e232a4ac6be3f05929fff"
)
CHAPTER6_FINITE_BAND_EXPECTED_GZIP_SHA256 = (
    "8aa281ad64b8263b74bdc6147511a1760d95a23f95636f568bd116588f698d6a"
)
CHAPTER6_FINITE_BAND_PHYSICAL_CONTRACT = {
    "beta_hex": "0x1.0000000000000p+0",
    "beta_stacking_energy_hex": "0x1.3333333333333p-2",
    "angular_excluded_scale_hex": "0x1.6666666666666p-1",
    "maier_saupe_strength_hex": "0x1.999999999999ap-2",
    "persistence_length_hex": "0x1.4000000000000p+3",
    "fixed_molecular_density": True,
    "axisymmetric_even_legendre_basis": True,
}
CHAPTER6_FINITE_BAND_PROVENANCE = (
    _ROOT
    / "data"
    / "processed"
    / "chapter6-finite-band-source"
    / "chapter6_finite_band_source_provenance_v1.json"
)
CHAPTER6_FINITE_BAND_PROVENANCE_SHA256 = (
    "c9c524f3fa8d066c11625f765c7a6585f84223e3a56406d1007de122b5ae6c1a"
)


@dataclass(frozen=True)
class Chapter6WLCFiniteBandSourceResponseRow:
    certificate_id: str
    source_fingerprint: str
    canonical_stream_sha256: str
    compressed_artifact_sha256: str
    record_count: int
    minimum_degree: int
    maximum_degree: int
    response: Chapter6WLCFiniteBandSourceResponse
    exact_source_keys: bool
    artifact_verified: bool
    authoritative_source_evaluated: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCFiniteBandModalArtifactRow:
    source_state_fingerprint: str
    source_fingerprint: str
    canonical_stream_sha256: str
    compressed_artifact_sha256: str
    record_count: int
    exact_source_keys: bool
    provenance_verified: bool
    canonical_replay_verified: bool
    frozen_hashes_verified: bool
    finite_l200_response_certified: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def modal_evidence_closed(self) -> bool:
        return bool(
            _valid_hash(self.source_state_fingerprint)
            and _valid_hash(self.source_fingerprint)
            and _valid_hash(self.canonical_stream_sha256)
            and _valid_hash(self.compressed_artifact_sha256)
            and self.record_count == len(CHAPTER6_FINITE_BAND_DEGREES)
            and self.exact_source_keys
            and self.provenance_verified
            and self.canonical_replay_verified
            and not self.finite_l200_response_certified
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            in (
                "chapter6_finite_band_modal_artifact_created",
                "chapter6_finite_band_modal_artifact_frozen",
            )
        )


@dataclass(frozen=True)
class _AuthoritativeContext:
    source_fingerprint: str
    source_state_fingerprint: str
    legacy_source_fingerprint: str
    high_root: Any
    low_context: Any
    high_data: Any
    cell: Any
    gaunt_by_degree: dict[int, np.ndarray]
    weight_by_degree: dict[int, float]
    low_response_upper: float
    tail_response_upper: float
    low_residual_upper: float
    high_residual_upper: float
    low_coordinate_radius: float
    high_working_radius: float
    exterior_cross_upper: float
    fixed_mass_response_psd_certified: bool
    same_operator_response_certified: bool
    low_residual_energy_norm_certified: bool
    small_box_response_certified: bool
    exterior_cross_certified: bool
    tail_response_certified: bool


@dataclass(frozen=True)
class _ModalArtifactContext:
    source_state_fingerprint: str
    source_fingerprint: str
    weight_by_degree: dict[int, float]


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            "smoke",
            "build",
            "build-shard",
            "finalize",
            "finalize-modal",
            "modal",
            "full",
        ),
        default="smoke",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
    )
    parser.add_argument(
        "--artifact",
        default=CHAPTER6_FINITE_BAND_ARTIFACT,
    )
    parser.add_argument(
        "--taylor-artifact",
        default=CHAPTER6_FINITE_BAND_TAYLOR_ARTIFACT,
    )
    parser.add_argument("--minimum-degree", type=int, default=10)
    parser.add_argument("--maximum-degree", type=int, default=240)
    return parser.parse_args(argv)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact_hashes_match(canonical: bytes, compressed: bytes) -> bool:
    return bool(
        _valid_hash(CHAPTER6_FINITE_BAND_EXPECTED_CANONICAL_SHA256)
        and _valid_hash(CHAPTER6_FINITE_BAND_EXPECTED_GZIP_SHA256)
        and _sha256(canonical)
        == CHAPTER6_FINITE_BAND_EXPECTED_CANONICAL_SHA256
        and _sha256(compressed)
        == CHAPTER6_FINITE_BAND_EXPECTED_GZIP_SHA256
    )


def _load_finite_band_provenance(
    path: Path = CHAPTER6_FINITE_BAND_PROVENANCE,
) -> dict[str, Any]:
    payload = path.read_bytes()
    if _sha256(payload) != CHAPTER6_FINITE_BAND_PROVENANCE_SHA256:
        raise RuntimeError("finite-band provenance SHA256 mismatch")
    manifest = json.loads(payload)
    if not (
        isinstance(manifest, dict)
        and manifest.get("manifest_id")
        == "chapter6-finite-band-source-provenance-v1"
        and manifest.get("schema_version") == 1
        and manifest.get("certificate_id")
        == CHAPTER6_FINITE_BAND_CERTIFICATE_ID
    ):
        raise RuntimeError("finite-band provenance schema mismatch")
    degree = manifest.get("degree_contract")
    if not (
        isinstance(degree, dict)
        and degree.get("minimum") == 10
        and degree.get("maximum") == 240
        and degree.get("step") == 2
        and degree.get("count") == len(CHAPTER6_FINITE_BAND_DEGREES)
    ):
        raise RuntimeError("finite-band provenance degree mismatch")
    source = manifest.get("source_state")
    if not (
        isinstance(source, dict)
        and _valid_hash(source.get("source_state_fingerprint", ""))
        and _valid_hash(source.get("canonical_modal_source_fingerprint", ""))
        and _valid_hash(source.get("field_coefficients_sha256", ""))
        and _valid_hash(source.get("snapshot_sha256", ""))
        and source.get("coordinate_normalization")
        == "interaction-energy-whitened-v1"
        and source.get("zero_high_base") is True
    ):
        raise RuntimeError("finite-band provenance source mismatch")
    snapshot_path = _ROOT / str(source.get("snapshot_path", ""))
    snapshot_payload = snapshot_path.read_bytes()
    if _sha256(snapshot_payload) != source["snapshot_sha256"]:
        raise RuntimeError("finite-band source snapshot SHA256 mismatch")
    snapshot = json.loads(snapshot_payload)
    snapshot_fingerprint = chapter6_wlc_state_fingerprint(
        angular_basis_maximum_degree=snapshot["angular_basis_maximum_degree"],
        molecular_density_hex=snapshot["molecular_density_hex"],
        lambda_effective_hex=snapshot["lambda_effective_hex"],
        field_coefficients_hex=snapshot["field_coefficients_hex"],
    )
    field_hash = _sha256(
        json.dumps(
            snapshot["field_coefficients_hex"],
            separators=(",", ":"),
        ).encode("ascii")
    )
    if not (
        snapshot_fingerprint == source["source_state_fingerprint"]
        and snapshot.get("source_state_fingerprint") == snapshot_fingerprint
        and snapshot.get("molecular_density_hex")
        == source.get("molecular_density_hex")
        and snapshot.get("lambda_effective_hex")
        == source.get("lambda_effective_hex")
        and field_hash == source["field_coefficients_sha256"]
    ):
        raise RuntimeError("finite-band source snapshot mismatch")
    legacy = manifest.get("legacy_source_contract")
    legacy_fingerprints = (
        legacy.get("source_fingerprints") if isinstance(legacy, dict) else None
    )
    if not (
        isinstance(legacy_fingerprints, list)
        and legacy_fingerprints
        and all(_valid_hash(value) for value in legacy_fingerprints)
    ):
        raise RuntimeError("finite-band legacy provenance mismatch")
    checkpoints = manifest.get("checkpoint_contracts")
    if not (
        isinstance(checkpoints, list)
        and len(checkpoints) == 2
        and sum(int(row.get("record_count", -1)) for row in checkpoints)
        == len(CHAPTER6_FINITE_BAND_DEGREES)
        and all(_valid_hash(row.get("sha256", "")) for row in checkpoints)
    ):
        raise RuntimeError("finite-band checkpoint provenance mismatch")
    claims = manifest.get("claim_boundary")
    if not isinstance(claims, dict) or not claims or any(claims.values()):
        raise RuntimeError("finite-band broad claims must remain false")
    return manifest


def _source_fingerprint(source_state_fingerprint: str) -> str:
    if not _valid_hash(source_state_fingerprint):
        raise ValueError("source_state_fingerprint must be a SHA256 value")
    payload = {
        "certificate_id": CHAPTER6_FINITE_BAND_CERTIFICATE_ID,
        "physical_contract": CHAPTER6_FINITE_BAND_PHYSICAL_CONTRACT,
        "source_state_fingerprint": source_state_fingerprint,
        "finite_band_degrees": list(CHAPTER6_FINITE_BAND_DEGREES),
        "precision_bits": CHAPTER6_FINITE_BAND_PRECISION_BITS,
        "length_cutoff": CHAPTER6_FINITE_BAND_LENGTH_CUTOFF,
        "low_direction_indices": list(
            CHAPTER6_FINITE_BAND_LOW_DIRECTION_INDICES
        ),
        "low_coordinate_radius": repr(
            transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS / 16.0
        ),
        "lambda_domain_radius": repr(
            transport_checker.CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
        ),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return _sha256(encoded)


def _legacy_source_fingerprint(high_root: Any) -> str:
    state = high_root.result.state
    generator = np.asarray(
        state.propagator.generator,
        dtype="<f8",
        order="C",
    )
    payload = {
        "certificate_id": CHAPTER6_FINITE_BAND_CERTIFICATE_ID,
        "maximum_degree": int(state.basis.maximum_degree),
        "molecular_density": float(state.target_molecular_density).hex(),
        "lambda_effective": float(
            high_root.result.lambda_effective
        ).hex(),
        "field_coefficients": [
            float(value).hex() for value in state.field_coefficients
        ],
        "generator_sha256": _sha256(generator.tobytes(order="C")),
        "low_coordinate_radius": float(
            transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS / 16.0
        ).hex(),
        "lambda_domain_radius": float(
            transport_checker.CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
        ).hex(),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return _sha256(encoded)


def _authoritative_context() -> _AuthoritativeContext:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required")
    low_root = source_checker._authoritative_l60_root()
    source, high_field = sobolev_checker._evaluate_authoritative_row(200, None)
    if sobolev_checker._failed_gate(source, expected_maximum_degree=200):
        raise RuntimeError("L200 source prerequisite did not close")
    high_root = sobolev_checker._solve_refined_root(200, high_field)
    low_context = box_checker._authoritative_context_from_root(low_root)
    high_data = transport_checker._high_angular_data(high_root)
    radius = transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS / 16.0
    cell = transport_checker._evaluate_l200_box(
        coordinate_bounds=((-radius, radius),) * 4,
        lambda_domain_radius=(
            transport_checker.CHAPTER6_TRANSPORT_SYMMETRIC_LAMBDA_RADIUS
        ),
        high_root=high_root,
        low_context=low_context,
        high_data=high_data,
    )
    low_response = transport_checker._quadratic_upper(cell)
    field_error = (
        2.0
        * source.total_interaction_embedding
        * transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS
    )
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        high_root,
        field_error_bound=field_error,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    tail_closed = bool(
        neighborhood.reference_transfer_enclosed
        and 0.0 < neighborhood.contraction_ratio < 1.0
    )
    exterior = exterior_checker._evaluate_full_row()
    exterior_closed = bool(
        exterior_checker._failed_gate(exterior, expected_full=True) is None
    )
    psd_theorem = evaluate_chapter6_fixed_mass_response_psd_theorem(
        normalized_fixed_mass_hessian_identified=False,
        energy_whitening_isometry_certified=False,
        mass_susceptibility_positive=bool(cell.susceptibility_positive),
    )

    basis = high_root.result.state.basis
    gaunts = mode_checker._restricted_high_gaunt_matrices(
        basis,
        CHAPTER6_FINITE_BAND_DEGREES,
    )
    density = float(high_root.result.state.target_molecular_density)
    excluded = (
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
    )
    weights = tuple(
        -2.0
        * excluded
        * density
        * chapter6_onsager_even_eigenvalue_closed_form(degree)
        for degree in CHAPTER6_FINITE_BAND_DEGREES
    )
    if any(not math.isfinite(weight) or weight <= 0.0 for weight in weights):
        raise RuntimeError("finite-band interaction weights must be positive")
    state = high_root.result.state
    source_state_fingerprint = chapter6_wlc_state_fingerprint(
        angular_basis_maximum_degree=int(state.basis.maximum_degree),
        molecular_density_hex=float(
            state.target_molecular_density
        ).hex(),
        lambda_effective_hex=float(
            high_root.result.lambda_effective
        ).hex(),
        field_coefficients_hex=tuple(
            float(value).hex() for value in state.field_coefficients
        ),
    )
    return _AuthoritativeContext(
        source_fingerprint=_source_fingerprint(source_state_fingerprint),
        source_state_fingerprint=source_state_fingerprint,
        legacy_source_fingerprint=_legacy_source_fingerprint(high_root),
        high_root=high_root,
        low_context=low_context,
        high_data=high_data,
        cell=cell,
        gaunt_by_degree=dict(zip(CHAPTER6_FINITE_BAND_DEGREES, gaunts)),
        weight_by_degree=dict(zip(CHAPTER6_FINITE_BAND_DEGREES, weights)),
        low_response_upper=low_response,
        tail_response_upper=neighborhood.contraction_ratio,
        low_residual_upper=0.0,
        high_residual_upper=source.energy_residual_bound,
        low_coordinate_radius=radius,
        high_working_radius=(
            transport_checker.CHAPTER6_TRANSPORT_WORKING_RADIUS
        ),
        exterior_cross_upper=exterior.fixed_mass_cross_upper,
        fixed_mass_response_psd_certified=psd_theorem.closed,
        same_operator_response_certified=False,
        low_residual_energy_norm_certified=False,
        small_box_response_certified=bool(cell.closed and tail_closed),
        exterior_cross_certified=exterior_closed,
        tail_response_certified=tail_closed,
    )


def _modal_record(
    context: _AuthoritativeContext,
    degree: int,
) -> dict[str, Any]:
    if degree not in CHAPTER6_FINITE_BAND_DEGREES:
        raise ValueError("degree is outside P10 through P240")
    started = time.perf_counter()
    gaunt = context.gaunt_by_degree[degree]
    weight = context.weight_by_degree[degree]
    cell = context.cell
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER6_FINITE_BAND_PRECISION_BITS
        direction = _arb_matrix_from_binary64(gaunt, arb_mat) * (
            -chapter6_enclose_binary64(weight).sqrt()
        )
        base_generator = (
            cell.correlated_common_generator_block_families[0][0]
        )
        diagonal = (
            evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base(
                base_generator_ball=base_generator,
                direction_matrix_ball=direction,
                activity_ball=cell.activity_ball,
                target_molecular_density_ball=(
                    cell.target_molecular_density_ball
                ),
                spectral_gap_lower=cell.spectral_gap_lower,
                length_cutoff=CHAPTER6_FINITE_BAND_LENGTH_CUTOFF,
                precision_bits=CHAPTER6_FINITE_BAND_PRECISION_BITS,
            )
        )
        diagonal_upper = _outward_float_upper(
            abs(diagonal.normalized_second_derivative_ball)
        )
        cross_results = tuple(
            evaluate_chapter6_arb_correlated_one_high_first_response(
                generator_coefficient_blocks=(
                    cell.correlated_common_generator_block_families[index][
                        :2
                    ]
                ),
                high_direction_ball=direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=cell.spectral_gap_lower,
                precision_bits=CHAPTER6_FINITE_BAND_PRECISION_BITS,
            )
            for index in CHAPTER6_FINITE_BAND_LOW_DIRECTION_INDICES
        )
        cross_uppers = tuple(
            _outward_float_upper(
                abs(result.normalized_one_high_first_derivative_ball)
            )
            for result in cross_results
        )
    finally:
        ctx.prec = previous
    diagonal_closed = bool(
        diagonal.closed
        and diagonal.normalized_second_derivative_ball.is_finite()
    )
    cross_closed = bool(
        len(cross_results) == 4
        and all(result.closed for result in cross_results)
    )
    enclosed = bool(
        diagonal_closed
        and cross_closed
        and math.isfinite(diagonal_upper)
        and diagonal_upper >= 0.0
        and all(math.isfinite(value) and value >= 0.0 for value in cross_uppers)
    )
    return {
        "certificate_id": CHAPTER6_FINITE_BAND_CERTIFICATE_ID,
        "source_fingerprint": context.source_fingerprint,
        "degree": degree,
        "interaction_weight": weight,
        "diagonal_response_upper": diagonal_upper,
        "low_cross_component_uppers": list(cross_uppers),
        "fixed_mass_diagonal_enclosed": diagonal_closed,
        "every_low_cross_enclosed": cross_closed,
        "modal_response_enclosed": enclosed,
        "elapsed_seconds": time.perf_counter() - started,
        "status": (
            "chapter6_finite_band_modal_response_enclosed"
            if enclosed
            else "chapter6_finite_band_modal_response_open"
        ),
    }


def _record_matches(
    record: dict[str, Any],
    *,
    source_fingerprint: str,
    expected_weight: float | None = None,
) -> bool:
    try:
        degree = record["degree"]
        components = tuple(record["low_cross_component_uppers"])
        weight = float(record["interaction_weight"])
        weight_matches = bool(
            expected_weight is None
            or math.isclose(
                weight,
                expected_weight,
                rel_tol=1e-12,
                abs_tol=0.0,
            )
        )
        return bool(
            record["certificate_id"]
            == CHAPTER6_FINITE_BAND_CERTIFICATE_ID
            and record["source_fingerprint"] == source_fingerprint
            and isinstance(degree, int)
            and not isinstance(degree, bool)
            and degree in CHAPTER6_FINITE_BAND_DEGREES
            and math.isfinite(weight)
            and weight > 0.0
            and weight_matches
            and math.isfinite(float(record["diagonal_response_upper"]))
            and float(record["diagonal_response_upper"]) >= 0.0
            and len(components) == 4
            and all(
                math.isfinite(float(value)) and float(value) >= 0.0
                for value in components
            )
            and record["fixed_mass_diagonal_enclosed"] is True
            and record["every_low_cross_enclosed"] is True
            and record["modal_response_enclosed"] is True
            and record["status"]
            == "chapter6_finite_band_modal_response_enclosed"
        )
    except (KeyError, TypeError, ValueError):
        return False


def _records_by_degree(
    records: Iterable[dict[str, Any]],
    *,
    source_fingerprint: str,
    expected_weight_by_degree: dict[int, float] | None = None,
    require_complete: bool,
) -> dict[int, dict[str, Any]]:
    accepted: dict[int, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid record")
        raw_degree = record.get("degree")
        expected_weight = None
        if expected_weight_by_degree is not None:
            if (
                not isinstance(raw_degree, int)
                or isinstance(raw_degree, bool)
            ):
                raise ValueError("invalid or foreign record")
            expected_weight = expected_weight_by_degree.get(raw_degree)
        if not _record_matches(
            record,
            source_fingerprint=source_fingerprint,
            expected_weight=expected_weight,
        ):
            raise ValueError("invalid or foreign record")
        degree = int(record["degree"])
        if degree in accepted:
            raise ValueError("duplicate degree record")
        accepted[degree] = record
    expected = set(CHAPTER6_FINITE_BAND_DEGREES)
    if not set(accepted).issubset(expected):
        raise ValueError("foreign degree record")
    if require_complete and set(accepted) != expected:
        raise ValueError("missing degree record")
    return accepted


def _selected_degrees(
    minimum_degree: int,
    maximum_degree: int,
) -> tuple[int, ...]:
    if minimum_degree > maximum_degree:
        raise ValueError("degree range must be ordered")
    if minimum_degree % 2 or maximum_degree % 2:
        raise ValueError("degree range endpoints must be even")
    selected = tuple(
        degree
        for degree in CHAPTER6_FINITE_BAND_DEGREES
        if minimum_degree <= degree <= maximum_degree
    )
    if (
        not selected
        or selected[0] != minimum_degree
        or selected[-1] != maximum_degree
    ):
        raise ValueError("degree range must lie within P10 through P240")
    return selected


def _canonical_stream(records: Iterable[dict[str, Any]]) -> bytes:
    ordered = sorted(records, key=lambda record: int(record["degree"]))
    return b"".join(
        (
            json.dumps(
                record,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for record in ordered
    )


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.exists():
        return ()
    if path.suffix == ".gz":
        stream_context = gzip.open(path, mode="rt", encoding="utf-8")
    else:
        stream_context = path.open(mode="r", encoding="utf-8")
    with stream_context as stream:
        return tuple(json.loads(line) for line in stream if line.strip())


def _merge_checkpoint_records(
    paths: Iterable[Path],
    *,
    source_fingerprint: str,
    authorized_legacy_source_fingerprints: Iterable[str] = (),
    authorized_legacy_checkpoint_sha256s: Iterable[str] = (),
    expected_weight_by_degree: dict[int, float] | None = None,
    require_complete: bool,
) -> dict[int, dict[str, Any]]:
    legacy_fingerprints = frozenset(authorized_legacy_source_fingerprints)
    legacy_checkpoint_hashes = frozenset(
        authorized_legacy_checkpoint_sha256s
    )
    records: list[dict[str, Any]] = []
    for path in paths:
        path_records = _read_jsonl(path)
        contains_legacy = any(
            record.get("source_fingerprint") in legacy_fingerprints
            for record in path_records
        )
        if contains_legacy and _sha256(path.read_bytes()) not in (
            legacy_checkpoint_hashes
        ):
            raise ValueError("unauthorized legacy checkpoint")
        for record in path_records:
            if record.get("source_fingerprint") == source_fingerprint:
                records.append(record)
                continue
            legacy_source_fingerprint = record.get("source_fingerprint")
            if (
                legacy_source_fingerprint not in legacy_fingerprints
                or not _record_matches(
                    record,
                    source_fingerprint=legacy_source_fingerprint,
                )
            ):
                raise ValueError("invalid or foreign record")
            records.append(
                {
                    **record,
                    "source_fingerprint": source_fingerprint,
                }
            )
    return _records_by_degree(
        records,
        source_fingerprint=source_fingerprint,
        expected_weight_by_degree=expected_weight_by_degree,
        require_complete=require_complete,
    )


def _append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    )
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _freeze_artifact(
    path: Path,
    records: Iterable[dict[str, Any]],
) -> tuple[str, str]:
    canonical = _canonical_stream(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            mtime=0,
        ) as stream:
            stream.write(canonical)
        raw.flush()
        os.fsync(raw.fileno())
    temporary.replace(path)
    compressed = path.read_bytes()
    return _sha256(canonical), _sha256(compressed)


def _authorized_modal_provenance() -> tuple[
    _ModalArtifactContext,
    tuple[str, ...],
    tuple[str, ...],
]:
    manifest = _load_finite_band_provenance()
    source = manifest["source_state"]
    source_state_fingerprint = str(source["source_state_fingerprint"])
    source_fingerprint = _source_fingerprint(source_state_fingerprint)
    if source["canonical_modal_source_fingerprint"] != source_fingerprint:
        raise RuntimeError("finite-band provenance source-state mismatch")
    expected_physical = {
        key: CHAPTER6_FINITE_BAND_PHYSICAL_CONTRACT[key]
        for key in (
            "beta_hex",
            "beta_stacking_energy_hex",
            "angular_excluded_scale_hex",
            "maier_saupe_strength_hex",
            "persistence_length_hex",
        )
    }
    if manifest.get("physical_parameters") != expected_physical:
        raise RuntimeError("finite-band physical provenance mismatch")
    density = float.fromhex(source["molecular_density_hex"])
    excluded = float.fromhex(expected_physical["angular_excluded_scale_hex"])
    weights = {
        degree: (
            -2.0
            * excluded
            * density
            * chapter6_onsager_even_eigenvalue_closed_form(degree)
        )
        for degree in CHAPTER6_FINITE_BAND_DEGREES
    }
    return (
        _ModalArtifactContext(
            source_state_fingerprint=source_state_fingerprint,
            source_fingerprint=source_fingerprint,
            weight_by_degree=weights,
        ),
        tuple(
            manifest["legacy_source_contract"]["source_fingerprints"]
        ),
        tuple(row["sha256"] for row in manifest["checkpoint_contracts"]),
    )


def _modal_artifact_row(
    *,
    context: _AuthoritativeContext | _ModalArtifactContext,
    records: Iterable[dict[str, Any]],
    canonical: bytes,
    compressed: bytes,
    provenance_verified: bool,
) -> Chapter6WLCFiniteBandModalArtifactRow:
    accepted = _records_by_degree(
        records,
        source_fingerprint=context.source_fingerprint,
        expected_weight_by_degree=context.weight_by_degree,
        require_complete=True,
    )
    canonical_replay = _canonical_stream(accepted.values())
    replay_verified = bool(
        canonical == canonical_replay
        and gzip.decompress(compressed) == canonical
    )
    frozen = bool(
        replay_verified and _artifact_hashes_match(canonical, compressed)
    )
    return Chapter6WLCFiniteBandModalArtifactRow(
        source_state_fingerprint=context.source_state_fingerprint,
        source_fingerprint=context.source_fingerprint,
        canonical_stream_sha256=_sha256(canonical),
        compressed_artifact_sha256=_sha256(compressed),
        record_count=len(accepted),
        exact_source_keys=True,
        provenance_verified=provenance_verified,
        canonical_replay_verified=replay_verified,
        frozen_hashes_verified=frozen,
        finite_l200_response_certified=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_finite_band_modal_artifact_frozen"
            if frozen
            else "chapter6_finite_band_modal_artifact_created"
        ),
    )


def _finalize_modal_artifact(
    checkpoint_paths: Iterable[str],
    artifact_path: str,
) -> Chapter6WLCFiniteBandModalArtifactRow:
    context, legacy_fingerprints, checkpoint_hashes = (
        _authorized_modal_provenance()
    )
    paths = tuple(Path(path) for path in checkpoint_paths)
    if not paths:
        raise ValueError("at least one checkpoint is required")
    accepted = _merge_checkpoint_records(
        paths,
        source_fingerprint=context.source_fingerprint,
        authorized_legacy_source_fingerprints=legacy_fingerprints,
        authorized_legacy_checkpoint_sha256s=checkpoint_hashes,
        expected_weight_by_degree=context.weight_by_degree,
        require_complete=True,
    )
    _freeze_artifact(Path(artifact_path), accepted.values())
    compressed = Path(artifact_path).read_bytes()
    canonical = gzip.decompress(compressed)
    return _modal_artifact_row(
        context=context,
        records=accepted.values(),
        canonical=canonical,
        compressed=compressed,
        provenance_verified=True,
    )


def _replay_modal_artifact(
    artifact_path: str,
) -> Chapter6WLCFiniteBandModalArtifactRow:
    context, _, _ = _authorized_modal_provenance()
    compressed = Path(artifact_path).read_bytes()
    canonical = gzip.decompress(compressed)
    records = tuple(
        json.loads(line)
        for line in canonical.decode("utf-8").splitlines()
        if line.strip()
    )
    return _modal_artifact_row(
        context=context,
        records=records,
        canonical=canonical,
        compressed=compressed,
        provenance_verified=True,
    )


def _build_row(
    *,
    records: Iterable[dict[str, Any]],
    source_fingerprint: str,
    canonical_stream_sha256: str,
    compressed_artifact_sha256: str,
    low_response_upper: float,
    tail_response_upper: float,
    low_residual_upper: float,
    high_residual_upper: float,
    low_coordinate_radius: float,
    high_working_radius: float,
    exterior_cross_upper: float,
    finite_band_cross_taylor_upper: float,
    finite_band_cross_taylor_certified: bool,
    fixed_mass_response_psd_certified: bool,
    same_operator_response_certified: bool,
    low_residual_energy_norm_certified: bool,
    small_box_response_certified: bool,
    exterior_cross_certified: bool,
    tail_response_certified: bool,
    authoritative_source_evaluated: bool,
    artifact_verified: bool,
    expected_weight_by_degree: dict[int, float],
) -> Chapter6WLCFiniteBandSourceResponseRow:
    accepted = _records_by_degree(
        records,
        source_fingerprint=source_fingerprint,
        expected_weight_by_degree=expected_weight_by_degree,
        require_complete=True,
    )
    modal = tuple(
        Chapter6WLCFiniteBandModalResponse(
            degree=degree,
            diagonal_response_upper=float(
                accepted[degree]["diagonal_response_upper"]
            ),
            low_cross_component_uppers=tuple(
                float(value)
                for value in accepted[degree][
                    "low_cross_component_uppers"
                ]
            ),
            modal_response_enclosed=True,
            status="chapter6_finite_band_modal_response_enclosed",
        )
        for degree in CHAPTER6_FINITE_BAND_DEGREES
    )
    prerequisite = bool(
        authoritative_source_evaluated and artifact_verified
    )
    response = evaluate_chapter6_wlc_finite_band_source_response(
        modal_responses=modal,
        low_response_upper=low_response_upper,
        tail_response_upper=tail_response_upper,
        low_residual_upper=low_residual_upper,
        high_residual_upper=high_residual_upper,
        low_coordinate_radius=low_coordinate_radius,
        high_working_radius=high_working_radius,
        exterior_cross_upper=exterior_cross_upper,
        finite_band_cross_taylor_upper=finite_band_cross_taylor_upper,
        finite_band_cross_taylor_certified=bool(
            finite_band_cross_taylor_certified and prerequisite
        ),
        fixed_mass_response_psd_certified=bool(
            fixed_mass_response_psd_certified and prerequisite
        ),
        same_operator_response_certified=bool(
            same_operator_response_certified and prerequisite
        ),
        low_residual_energy_norm_certified=bool(
            low_residual_energy_norm_certified and prerequisite
        ),
        small_box_response_certified=bool(
            small_box_response_certified and prerequisite
        ),
        exterior_cross_certified=bool(
            exterior_cross_certified and prerequisite
        ),
        tail_response_certified=bool(
            tail_response_certified and prerequisite
        ),
        authoritative_source_evaluated=prerequisite,
    )
    status = (
        "chapter6_finite_band_source_response_artifact_closed"
        if response.closed
        else "chapter6_finite_band_source_response_artifact_open"
    )
    return Chapter6WLCFiniteBandSourceResponseRow(
        certificate_id=CHAPTER6_FINITE_BAND_CERTIFICATE_ID,
        source_fingerprint=source_fingerprint,
        canonical_stream_sha256=canonical_stream_sha256,
        compressed_artifact_sha256=compressed_artifact_sha256,
        record_count=len(accepted),
        minimum_degree=min(accepted),
        maximum_degree=max(accepted),
        response=response,
        exact_source_keys=True,
        artifact_verified=bool(artifact_verified),
        authoritative_source_evaluated=bool(
            authoritative_source_evaluated
        ),
        status=status,
    )


def _synthetic_records() -> tuple[dict[str, Any], ...]:
    diagonal_total = 0.0082
    cross_total = 0.018
    diagonal = diagonal_total / len(CHAPTER6_FINITE_BAND_DEGREES)
    component = cross_total / math.sqrt(
        4 * len(CHAPTER6_FINITE_BAND_DEGREES)
    )
    return tuple(
        {
            "certificate_id": CHAPTER6_FINITE_BAND_CERTIFICATE_ID,
            "source_fingerprint": "0" * 64,
            "degree": degree,
            "interaction_weight": 1e-4,
            "diagonal_response_upper": diagonal,
            "low_cross_component_uppers": [component] * 4,
            "fixed_mass_diagonal_enclosed": True,
            "every_low_cross_enclosed": True,
            "modal_response_enclosed": True,
            "status": "chapter6_finite_band_modal_response_enclosed",
        }
        for degree in CHAPTER6_FINITE_BAND_DEGREES
    )


def _evaluate_smoke_row() -> Chapter6WLCFiniteBandSourceResponseRow:
    return _build_row(
        records=_synthetic_records(),
        source_fingerprint="0" * 64,
        canonical_stream_sha256="0" * 64,
        compressed_artifact_sha256="0" * 64,
        low_response_upper=0.712663379440343,
        tail_response_upper=0.00437167343111419,
        low_residual_upper=0.0,
        high_residual_upper=0.00396112993373436,
        low_coordinate_radius=0.0045 / 16.0,
        high_working_radius=0.0045,
        exterior_cross_upper=0.00708784626637902,
        finite_band_cross_taylor_upper=0.018,
        finite_band_cross_taylor_certified=False,
        fixed_mass_response_psd_certified=False,
        same_operator_response_certified=False,
        low_residual_energy_norm_certified=False,
        small_box_response_certified=False,
        exterior_cross_certified=False,
        tail_response_certified=False,
        authoritative_source_evaluated=False,
        artifact_verified=False,
        expected_weight_by_degree={
            degree: 1e-4 for degree in CHAPTER6_FINITE_BAND_DEGREES
        },
    )


def _authoritative_taylor_response(
    artifact_path: str,
    *,
    context: _AuthoritativeContext,
) -> Any:
    try:
        from scripts import (
            check_chapter6_wlc_finite_band_cross_taylor as taylor_checker,
        )
    except ModuleNotFoundError:
        import check_chapter6_wlc_finite_band_cross_taylor as taylor_checker

    row = taylor_checker._evaluate_full_row(
        artifact_path,
        context=context,
    )
    failure = taylor_checker._failed_gate(row, expected_full=True)
    if failure is not None:
        raise RuntimeError(f"finite-band Taylor prerequisite failed: {failure}")
    if row.source_fingerprint != context.source_fingerprint:
        raise RuntimeError("finite-band Taylor source fingerprint mismatch")
    return row.response


def _evaluate_full_row(
    artifact_path: str = CHAPTER6_FINITE_BAND_ARTIFACT,
    *,
    taylor_artifact_path: str = CHAPTER6_FINITE_BAND_TAYLOR_ARTIFACT,
) -> Chapter6WLCFiniteBandSourceResponseRow:
    context = _authoritative_context()
    taylor = _authoritative_taylor_response(
        taylor_artifact_path,
        context=context,
    )
    path = Path(artifact_path)
    compressed = path.read_bytes()
    canonical = gzip.decompress(compressed)
    records = tuple(
        json.loads(line)
        for line in canonical.decode("utf-8").splitlines()
        if line.strip()
    )
    canonical_replay = _canonical_stream(records)
    artifact_verified = bool(
        canonical == canonical_replay
        and _artifact_hashes_match(canonical, compressed)
    )
    return _build_row(
        records=records,
        source_fingerprint=context.source_fingerprint,
        canonical_stream_sha256=_sha256(canonical),
        compressed_artifact_sha256=_sha256(compressed),
        low_response_upper=context.low_response_upper,
        tail_response_upper=context.tail_response_upper,
        low_residual_upper=context.low_residual_upper,
        high_residual_upper=context.high_residual_upper,
        low_coordinate_radius=context.low_coordinate_radius,
        high_working_radius=context.high_working_radius,
        exterior_cross_upper=context.exterior_cross_upper,
        finite_band_cross_taylor_upper=taylor.taylor_cross_upper,
        finite_band_cross_taylor_certified=taylor.closed,
        fixed_mass_response_psd_certified=(
            context.fixed_mass_response_psd_certified
        ),
        same_operator_response_certified=(
            context.same_operator_response_certified
        ),
        low_residual_energy_norm_certified=(
            context.low_residual_energy_norm_certified
        ),
        small_box_response_certified=(
            context.small_box_response_certified
        ),
        exterior_cross_certified=context.exterior_cross_certified,
        tail_response_certified=context.tail_response_certified,
        authoritative_source_evaluated=True,
        artifact_verified=artifact_verified,
        expected_weight_by_degree=context.weight_by_degree,
    )


def _build_artifact(
    checkpoint_path: str,
    artifact_path: str,
    *,
    taylor_artifact_path: str,
) -> Chapter6WLCFiniteBandSourceResponseRow:
    context = _authoritative_context()
    checkpoint = Path(checkpoint_path)
    accepted = _merge_checkpoint_records(
        (checkpoint,),
        source_fingerprint=context.source_fingerprint,
        expected_weight_by_degree=context.weight_by_degree,
        require_complete=False,
    )
    for index, degree in enumerate(CHAPTER6_FINITE_BAND_DEGREES, start=1):
        if degree in accepted:
            continue
        record = _modal_record(context, degree)
        if not _record_matches(
            record,
            source_fingerprint=context.source_fingerprint,
        ):
            raise RuntimeError(f"P{degree} modal response did not close")
        _append_checkpoint(checkpoint, record)
        accepted[degree] = record
        print(
            f"checkpoint={len(accepted)}/"
            f"{len(CHAPTER6_FINITE_BAND_DEGREES)} "
            f"degree=P{degree} "
            f"elapsed={float(record['elapsed_seconds']):.3f}s",
            flush=True,
        )
    if set(accepted) != set(CHAPTER6_FINITE_BAND_DEGREES):
        raise RuntimeError("finite-band checkpoint is incomplete")
    canonical_hash, compressed_hash = _freeze_artifact(
        Path(artifact_path),
        accepted.values(),
    )
    compressed = Path(artifact_path).read_bytes()
    canonical = gzip.decompress(compressed)
    taylor = _authoritative_taylor_response(
        taylor_artifact_path,
        context=context,
    )
    return _build_row(
        records=accepted.values(),
        source_fingerprint=context.source_fingerprint,
        canonical_stream_sha256=canonical_hash,
        compressed_artifact_sha256=compressed_hash,
        low_response_upper=context.low_response_upper,
        tail_response_upper=context.tail_response_upper,
        low_residual_upper=context.low_residual_upper,
        high_residual_upper=context.high_residual_upper,
        low_coordinate_radius=context.low_coordinate_radius,
        high_working_radius=context.high_working_radius,
        exterior_cross_upper=context.exterior_cross_upper,
        finite_band_cross_taylor_upper=taylor.taylor_cross_upper,
        finite_band_cross_taylor_certified=taylor.closed,
        fixed_mass_response_psd_certified=(
            context.fixed_mass_response_psd_certified
        ),
        same_operator_response_certified=(
            context.same_operator_response_certified
        ),
        low_residual_energy_norm_certified=(
            context.low_residual_energy_norm_certified
        ),
        small_box_response_certified=(
            context.small_box_response_certified
        ),
        exterior_cross_certified=context.exterior_cross_certified,
        tail_response_certified=context.tail_response_certified,
        authoritative_source_evaluated=True,
        artifact_verified=_artifact_hashes_match(canonical, compressed),
        expected_weight_by_degree=context.weight_by_degree,
    )


def _build_checkpoint_shard(
    checkpoint_path: str,
    *,
    minimum_degree: int,
    maximum_degree: int,
) -> tuple[int, int, int]:
    context = _authoritative_context()
    selected = _selected_degrees(minimum_degree, maximum_degree)
    checkpoint = Path(checkpoint_path)
    accepted = _merge_checkpoint_records(
        (checkpoint,),
        source_fingerprint=context.source_fingerprint,
        expected_weight_by_degree=context.weight_by_degree,
        require_complete=False,
    )
    for degree in selected:
        if degree in accepted:
            continue
        record = _modal_record(context, degree)
        if not _record_matches(
            record,
            source_fingerprint=context.source_fingerprint,
        ):
            raise RuntimeError(f"P{degree} modal response did not close")
        _append_checkpoint(checkpoint, record)
        accepted[degree] = record
        selected_complete = sum(
            present in accepted for present in selected
        )
        print(
            f"checkpoint={selected_complete}/{len(selected)} "
            f"total_records={len(accepted)} "
            f"degree=P{degree} "
            f"elapsed={float(record['elapsed_seconds']):.3f}s",
            flush=True,
        )
    selected_complete = sum(degree in accepted for degree in selected)
    if selected_complete != len(selected):
        raise RuntimeError("finite-band shard checkpoint is incomplete")
    return selected_complete, len(selected), len(accepted)


def _finalize_artifact(
    checkpoint_paths: Iterable[str],
    artifact_path: str,
    *,
    taylor_artifact_path: str,
) -> Chapter6WLCFiniteBandSourceResponseRow:
    context = _authoritative_context()
    paths = tuple(Path(path) for path in checkpoint_paths)
    if not paths:
        raise ValueError("at least one checkpoint is required")
    accepted = _merge_checkpoint_records(
        paths,
        source_fingerprint=context.source_fingerprint,
        expected_weight_by_degree=context.weight_by_degree,
        require_complete=True,
    )
    canonical_hash, compressed_hash = _freeze_artifact(
        Path(artifact_path),
        accepted.values(),
    )
    compressed = Path(artifact_path).read_bytes()
    canonical = gzip.decompress(compressed)
    taylor = _authoritative_taylor_response(
        taylor_artifact_path,
        context=context,
    )
    return _build_row(
        records=accepted.values(),
        source_fingerprint=context.source_fingerprint,
        canonical_stream_sha256=canonical_hash,
        compressed_artifact_sha256=compressed_hash,
        low_response_upper=context.low_response_upper,
        tail_response_upper=context.tail_response_upper,
        low_residual_upper=context.low_residual_upper,
        high_residual_upper=context.high_residual_upper,
        low_coordinate_radius=context.low_coordinate_radius,
        high_working_radius=context.high_working_radius,
        exterior_cross_upper=context.exterior_cross_upper,
        finite_band_cross_taylor_upper=taylor.taylor_cross_upper,
        finite_band_cross_taylor_certified=taylor.closed,
        fixed_mass_response_psd_certified=(
            context.fixed_mass_response_psd_certified
        ),
        same_operator_response_certified=(
            context.same_operator_response_certified
        ),
        low_residual_energy_norm_certified=(
            context.low_residual_energy_norm_certified
        ),
        small_box_response_certified=(
            context.small_box_response_certified
        ),
        exterior_cross_certified=context.exterior_cross_certified,
        tail_response_certified=context.tail_response_certified,
        authoritative_source_evaluated=True,
        artifact_verified=_artifact_hashes_match(canonical, compressed),
        expected_weight_by_degree=context.weight_by_degree,
    )


def _valid_hash(value: str) -> bool:
    return bool(
        len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _failed_gate(
    row: Chapter6WLCFiniteBandSourceResponseRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCFiniteBandSourceResponseRow):
        return "row_type"
    if not (
        row.certificate_id == CHAPTER6_FINITE_BAND_CERTIFICATE_ID
        and _valid_hash(row.source_fingerprint)
        and _valid_hash(row.canonical_stream_sha256)
        and _valid_hash(row.compressed_artifact_sha256)
        and row.record_count == len(CHAPTER6_FINITE_BAND_DEGREES)
        and row.minimum_degree == CHAPTER6_FINITE_BAND_DEGREES[0]
        and row.maximum_degree == CHAPTER6_FINITE_BAND_DEGREES[-1]
        and row.exact_source_keys
    ):
        return "artifact"
    if not (
        not row.response.nonzero_p10_base
        and not row.response.nonzero_p12_plus_base
        and not row.response.continuum_source
        and not row.response.continuum_coercivity
        and not row.response.full_sphere
    ):
        return "claim_boundary"
    if expected_full:
        if not (
            row.artifact_verified
            and row.authoritative_source_evaluated
            and row.response.closed
            and row.status
            == "chapter6_finite_band_source_response_artifact_closed"
        ):
            return "finite_band_budget"
    elif not (
        not row.artifact_verified
        and not row.authoritative_source_evaluated
        and not row.response.closed
        and row.status
        == "chapter6_finite_band_source_response_artifact_open"
    ):
        return "smoke_boundary"
    return None


def _print_row(row: Chapter6WLCFiniteBandSourceResponseRow) -> None:
    response = row.response
    print(f"source_fingerprint={row.source_fingerprint}")
    print(f"canonical_stream_sha256={row.canonical_stream_sha256}")
    print(
        "compressed_artifact_sha256="
        f"{row.compressed_artifact_sha256}"
    )
    print(f"record_count={row.record_count}")
    print(
        "finite_band_diagonal_response_upper="
        f"{response.finite_band_diagonal_response_upper:.15g}"
    )
    print(
        "direct_modal_cross_diagnostic_upper="
        f"{response.direct_modal_cross_diagnostic_upper:.15g}"
    )
    print(
        "finite_band_cross_response_upper="
        f"{response.finite_band_cross_response_upper:.15g}"
    )
    print(
        "finite_band_cross_taylor_certified="
        f"{int(response.finite_band_cross_taylor_certified)}"
    )
    print(
        "finite_l200_high_response_upper="
        f"{response.combined_high_response_upper:.15g}"
    )
    print(
        "finite_l200_cross_response_upper="
        f"{response.combined_cross_response_upper:.15g}"
    )
    print(f"tail_response_diagnostic={response.tail_response_upper:.15g}")
    print(f"exterior_cross_diagnostic={response.exterior_cross_upper:.15g}")
    print(
        "low_correction_upper="
        f"{response.low_correction_upper:.15g}"
    )
    print(
        "high_correction_upper="
        f"{response.high_correction_upper:.15g}"
    )
    print(
        "finite_l200_response_certified="
        f"{int(response.finite_l200_response_certified)}"
    )
    print(
        "finite_l200_linear_schur_certified="
        f"{int(response.finite_l200_linear_schur_certified)}"
    )
    print(
        "finite_l200_nonlinear_source_certified="
        f"{int(response.finite_l200_nonlinear_source_certified)}"
    )
    print(
        "same_operator_response_certified="
        f"{int(response.same_operator_response_certified)}"
    )
    print(
        "low_residual_energy_norm_certified="
        f"{int(response.low_residual_energy_norm_certified)}"
    )
    print(
        "fixed_mass_response_psd_certified="
        f"{int(response.fixed_mass_response_psd_certified)}"
    )
    print(f"nonzero_p10_base={int(response.nonzero_p10_base)}")
    print(
        "nonzero_p12_plus_base="
        f"{int(response.nonzero_p12_plus_base)}"
    )
    print(f"continuum_source={int(response.continuum_source)}")
    print(f"continuum_coercivity={int(response.continuum_coercivity)}")
    print(f"full_sphere={int(response.full_sphere)}")


def _print_modal_row(row: Chapter6WLCFiniteBandModalArtifactRow) -> None:
    print(f"source_state_fingerprint={row.source_state_fingerprint}")
    print(f"source_fingerprint={row.source_fingerprint}")
    print(f"canonical_stream_sha256={row.canonical_stream_sha256}")
    print(
        "compressed_artifact_sha256="
        f"{row.compressed_artifact_sha256}"
    )
    print(f"record_count={row.record_count}")
    print(f"exact_source_keys={int(row.exact_source_keys)}")
    print(f"provenance_verified={int(row.provenance_verified)}")
    print(
        "canonical_replay_verified="
        f"{int(row.canonical_replay_verified)}"
    )
    print(f"frozen_hashes_verified={int(row.frozen_hashes_verified)}")
    print(
        "finite_l200_response_certified="
        f"{int(row.finite_l200_response_certified)}"
    )
    print(f"continuum_source={int(row.continuum_source)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere={int(row.full_sphere)}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCFiniteBandSourceResponseRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    checkpoint_paths = tuple(
        arguments.checkpoint or (CHAPTER6_FINITE_BAND_CHECKPOINT,)
    )
    if evaluator is not None:
        row = evaluator()
    elif arguments.mode == "smoke":
        row = _evaluate_smoke_row()
    elif arguments.mode == "build":
        if len(checkpoint_paths) != 1:
            raise ValueError("build accepts exactly one checkpoint")
        row = _build_artifact(
            checkpoint_paths[0],
            arguments.artifact,
            taylor_artifact_path=arguments.taylor_artifact,
        )
    elif arguments.mode == "build-shard":
        if len(checkpoint_paths) != 1:
            raise ValueError("build-shard accepts exactly one checkpoint")
        complete, expected, total = _build_checkpoint_shard(
            checkpoint_paths[0],
            minimum_degree=arguments.minimum_degree,
            maximum_degree=arguments.maximum_degree,
        )
        print(f"mode={arguments.mode}")
        print(f"selected_record_count={complete}")
        print(f"selected_expected_count={expected}")
        print(f"checkpoint_record_count={total}")
        print(
            "check=passed: exact-key shard checkpoint complete; "
            "no aggregate certificate promoted"
        )
        return 0
    elif arguments.mode == "finalize-modal":
        modal_row = _finalize_modal_artifact(
            checkpoint_paths,
            arguments.artifact,
        )
        print(f"mode={arguments.mode}")
        _print_modal_row(modal_row)
        if not modal_row.modal_evidence_closed:
            print("check=failed:modal_artifact")
            return 1
        print(
            "check=passed: exact finite L200 P10-P240 modal artifact "
            "created; no PSD, Taylor, Schur, continuum, or full-sphere "
            "claim promoted"
        )
        return 0
    elif arguments.mode == "modal":
        modal_row = _replay_modal_artifact(arguments.artifact)
        print(f"mode={arguments.mode}")
        _print_modal_row(modal_row)
        if not (
            modal_row.modal_evidence_closed
            and modal_row.frozen_hashes_verified
        ):
            print("check=failed:modal_artifact_manifest")
            return 1
        print(
            "check=passed: frozen finite L200 P10-P240 modal artifact "
            "replayed; no stronger response claim promoted"
        )
        return 0
    elif arguments.mode == "finalize":
        row = _finalize_artifact(
            checkpoint_paths,
            arguments.artifact,
            taylor_artifact_path=arguments.taylor_artifact,
        )
    else:
        row = _evaluate_full_row(
            arguments.artifact,
            taylor_artifact_path=arguments.taylor_artifact,
        )
    print(f"mode={arguments.mode}")
    _print_row(row)
    failure = _failed_gate(
        row,
        expected_full=arguments.mode in ("build", "finalize", "full"),
    )
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    if arguments.mode == "smoke":
        print("check=passed: smoke structure only; no certificate evaluated")
    else:
        print(
            "check=passed: finite L200 P10-P240 response certified at the "
            "zero-high base; tail, continuum, and full-sphere transport "
            "remain open"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
