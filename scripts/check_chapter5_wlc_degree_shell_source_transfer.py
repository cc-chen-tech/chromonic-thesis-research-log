#!/usr/bin/env python3
"""Transfer explicit degree shells over the certified source rectangle."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import math

import numpy as np

from chromonic.chapter5_wlc_arb_full_sphere_response import (
    evaluate_chapter5_wlc_arb_full_sphere_finite_atlas,
)
from chromonic.chapter5_wlc_degree_resolved_tail import (
    Chapter5WLCDegreeShellResponse,
    assemble_chapter5_wlc_degree_shell_from_atlas,
    chapter5_wlc_degree_shell_quadrature_requirements,
)
from chromonic.chapter5_wlc_degree_shell_source_transfer import (
    Chapter5WLCDegreeShellSourceTransfer,
    apply_chapter5_wlc_degree_shell_source_transfer,
    certify_chapter5_wlc_degree_shell_source_transfer,
    extract_chapter5_wlc_rectangle_signed_order_responses,
)
from chromonic.chapter5_wlc_exact_full_sphere import (
    evaluate_chapter5_wlc_exact_source_generator_tube,
)
try:
    from scripts.check_chapter5_wlc_arb_full_sphere_exact_gaunt import (
        evaluate_chapter5_wlc_arb_exact_gaunt_source_configuration,
    )
    from scripts.check_chapter5_wlc_high_cubic_pilot import (
        _evaluate_smoke_row,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_full_sphere_exact_gaunt import (
        evaluate_chapter5_wlc_arb_exact_gaunt_source_configuration,
    )
    from check_chapter5_wlc_high_cubic_pilot import _evaluate_smoke_row


CHAPTER5_SHELL_TRANSFER_FIRST_DEGREE = 14
CHAPTER5_SHELL_TRANSFER_DEFAULT_MAXIMUM_DEGREE = 16
CHAPTER5_SHELL_TRANSFER_PRECISION_BITS = 128
CHAPTER5_SHELL_TRANSFER_TRIAL_LOWER_RATIO = 0.2


def _hash_update_array(digest: object, values: object) -> None:
    array = np.ascontiguousarray(values)
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(repr(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def _exact_center_evaluator_signature(source: object) -> str:
    digest = hashlib.sha256()
    digest.update(b"chapter5-degree-shell-exact-center-v1")
    digest.update(source.source_cache_signature.encode("ascii"))
    _hash_update_array(
        digest,
        source.exact_gaunt_atlas.mode_degrees,
    )
    _hash_update_array(
        digest,
        source.exact_gaunt_atlas.mode_orders,
    )
    _hash_update_array(
        digest,
        source.exact_gaunt_atlas.midpoint_tensors,
    )
    _hash_update_array(
        digest,
        source.exact_operator.generator_midpoint,
    )
    _hash_update_array(
        digest,
        source.exact_operator.interaction_weight_midpoints,
    )
    digest.update(float(source.lambda_effective).hex().encode("ascii"))
    digest.update(float(source.activity_prefactor).hex().encode("ascii"))
    digest.update(float(source.molecular_density).hex().encode("ascii"))
    return digest.hexdigest()


def _generator_tube_signature(
    *,
    source_signature: str,
    tube: object,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"chapter5-degree-shell-generator-tube-v1")
    digest.update(source_signature.encode("ascii"))
    digest.update(str(tube.maximum_degree).encode("ascii"))
    digest.update(str(tube.maximum_source_degree).encode("ascii"))
    digest.update(float(tube.low_energy_radius).hex().encode("ascii"))
    digest.update(float(tube.high_energy_radius).hex().encode("ascii"))
    _hash_update_array(digest, tube.generator_absolute_error_bounds)
    return digest.hexdigest()


def _interval_evaluator_signature(
    *,
    center_signature: str,
    generator_tube_signature: str,
    interval_spectral_gap_lower: float,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"chapter5-degree-shell-interval-response-v1")
    digest.update(center_signature.encode("ascii"))
    digest.update(generator_tube_signature.encode("ascii"))
    digest.update(interval_spectral_gap_lower.hex().encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class Chapter5WLCDegreeShellSourceTransferResult:
    """All explicit shells transferred over the S24 source rectangle."""

    maximum_degree: int
    shell_degrees: tuple[int, ...]
    source_signature: str
    source_low_radius: float
    source_high_radius: float
    generator_tube_signature: str
    center_shells: tuple[Chapter5WLCDegreeShellResponse, ...]
    source_transfers: tuple[Chapter5WLCDegreeShellSourceTransfer, ...]
    transferred_shells: tuple[Chapter5WLCDegreeShellResponse, ...]
    finite_source_closed: bool
    exact_gaunt_transferred: bool
    source_rectangle_certified: bool
    source_generator_tube_transferred: bool
    every_interval_response_block_closed: bool
    source_rectangle_transferred: bool
    remote_tail_enclosed: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str

    @property
    def inventory_closed(self) -> bool:
        expected_degrees = tuple(
            range(
                CHAPTER5_SHELL_TRANSFER_FIRST_DEGREE,
                self.maximum_degree + 1,
                2,
            )
        )
        return bool(
            self.maximum_degree >= CHAPTER5_SHELL_TRANSFER_FIRST_DEGREE
            and self.maximum_degree % 2 == 0
            and self.shell_degrees == expected_degrees
            and tuple(shell.shell_degree for shell in self.center_shells)
            == expected_degrees
            and tuple(
                transfer.center_shell.shell_degree
                for transfer in self.source_transfers
            )
            == expected_degrees
            and tuple(
                shell.shell_degree for shell in self.transferred_shells
            )
            == expected_degrees
            and len(self.center_shells)
            == len(self.source_transfers)
            == len(self.transferred_shells)
            == len(expected_degrees)
            and all(
                center.closed
                and not center.source_rectangle_transferred
                and transfer.closed
                and transfer.center_shell == center
                and transferred.closed
                and transferred.rectangle_enclosed
                and transferred.source_transfer_evidence_signature
                == transfer.evidence_signature
                and transferred.rectangle_trace_upper
                >= transfer.rectangle_trace_upper
                and center.source_signature == self.source_signature
                and transfer.source_signature == self.source_signature
                and math.isclose(
                    transfer.low_energy_radius,
                    self.source_low_radius,
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
                and math.isclose(
                    transfer.high_energy_radius,
                    self.source_high_radius,
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
                and transfer.generator_tube_signature
                == self.generator_tube_signature
                for center, transfer, transferred in zip(
                    self.center_shells,
                    self.source_transfers,
                    self.transferred_shells,
                )
            )
            and self.finite_source_closed
            and self.exact_gaunt_transferred
            and self.source_rectangle_certified
            and self.source_generator_tube_transferred
            and self.every_interval_response_block_closed
            and self.source_rectangle_transferred
            and self.status
            == "chapter5_wlc_degree_shell_source_transfer_closed"
        )

    @property
    def claim_boundary_closed(self) -> bool:
        return bool(
            not self.remote_tail_enclosed
            and not self.continuum_goldstone_quotient
            and not self.continuum_coercivity
        )

    @property
    def closed(self) -> bool:
        return bool(self.inventory_closed and self.claim_boundary_closed)


def evaluate_chapter5_wlc_degree_shell_source_transfer(
    maximum_degree: int,
) -> Chapter5WLCDegreeShellSourceTransferResult:
    """Run the exact-Gaunt interval response transfer for explicit shells."""

    if isinstance(maximum_degree, bool) or not isinstance(maximum_degree, int):
        raise TypeError("maximum_degree must be an even integer")
    maximum = int(maximum_degree)
    if maximum < CHAPTER5_SHELL_TRANSFER_FIRST_DEGREE or maximum % 2:
        raise ValueError("maximum_degree must be even and at least 14")
    polar, azimuthal = chapter5_wlc_degree_shell_quadrature_requirements(
        maximum
    )
    source = evaluate_chapter5_wlc_arb_exact_gaunt_source_configuration(
        maximum_degree=maximum,
        polar_quadrature_order=polar,
        azimuthal_quadrature_order=azimuthal,
        precision_bits=CHAPTER5_SHELL_TRANSFER_PRECISION_BITS,
    )
    source_proof = _evaluate_smoke_row()
    finite_source_closed = bool(
        source.atlas.closed
        and source.exact_gaunt_atlas.closed
        and source.exact_operator.closed
        and source.source_maximum_degree == 400
        and isinstance(source.source_cache_signature, str)
        and len(source.source_cache_signature) == 64
        and source.activity_closed
        and 0.0 <= source.activity_residual < 1e-10
        and 0.0 <= source.projected_field_residual < 1e-5
        and 0.0 <= source.quadrature_gaunt_maximum_defect < 1e-11
        and source.molecular_density > 0.0
        and source.spectral_gap_lower > 0.0
    )
    if not finite_source_closed:
        raise ValueError("exact-Gaunt finite source must be closed")
    if not bool(source_proof.continuum_source_enclosed):
        raise ValueError("continuum source rectangle must be certified")
    tube = evaluate_chapter5_wlc_exact_source_generator_tube(
        mode_degrees=source.exact_gaunt_atlas.mode_degrees,
        mode_orders=source.exact_gaunt_atlas.mode_orders,
        molecular_density=source.molecular_density,
        low_energy_radius=source_proof.source_low_radius,
        high_energy_radius=source_proof.source_high_radius,
        continuum_source_rectangle_certified=True,
        precision_bits=CHAPTER5_SHELL_TRANSFER_PRECISION_BITS,
    )
    if not tube.closed:
        raise ValueError("exact source generator tube must be closed")
    interval_gap = math.nextafter(
        source.spectral_gap_lower - tube.generator_error_row_sum_upper,
        -math.inf,
    )
    if interval_gap <= 0.0:
        raise ValueError("source generator tube exhausts the spectral gap")
    interval_atlas = evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
        generator=source.exact_operator.generator_midpoint,
        generator_absolute_error_bounds=(
            tube.generator_absolute_error_bounds
        ),
        gaunt_tensors=source.exact_gaunt_atlas.midpoint_tensors,
        mode_degrees=source.exact_gaunt_atlas.mode_degrees,
        mode_orders=source.exact_gaunt_atlas.mode_orders,
        field_coefficients=source.field_coefficients,
        interaction_weights=(
            source.exact_operator.interaction_weight_midpoints
        ),
        lambda_effective=source.lambda_effective,
        activity_prefactor=source.activity_prefactor,
        target_molecular_density=source.molecular_density,
        spectral_gap_lower=interval_gap,
        trial_lower_ratio=CHAPTER5_SHELL_TRANSFER_TRIAL_LOWER_RATIO,
        length_cutoff=1,
        precision_bits=CHAPTER5_SHELL_TRANSFER_PRECISION_BITS,
        exact_infinite_length=True,
    )
    center_signature = _exact_center_evaluator_signature(source)
    tube_signature = _generator_tube_signature(
        source_signature=source.source_cache_signature,
        tube=tube,
    )
    interval_signature = _interval_evaluator_signature(
        center_signature=center_signature,
        generator_tube_signature=tube_signature,
        interval_spectral_gap_lower=interval_gap,
    )
    shell_degrees = tuple(
        range(
            CHAPTER5_SHELL_TRANSFER_FIRST_DEGREE,
            maximum + 1,
            2,
        )
    )
    centers = []
    transfers = []
    transferred_shells = []
    for degree in shell_degrees:
        center = assemble_chapter5_wlc_degree_shell_from_atlas(
            atlas=source.atlas,
            mode_degrees=source.exact_gaunt_atlas.mode_degrees,
            shell_degree=degree,
            requested_maximum_degree=maximum,
            represented_maximum_degree=maximum,
            polar_quadrature_order=polar,
            azimuthal_quadrature_order=azimuthal,
            precision_bits=CHAPTER5_SHELL_TRANSFER_PRECISION_BITS,
            source_signature=source.source_cache_signature,
            evaluator_signature=center_signature,
        )
        rectangle_responses = (
            extract_chapter5_wlc_rectangle_signed_order_responses(
                interval_response_atlas=interval_atlas,
                mode_degrees=source.exact_gaunt_atlas.mode_degrees,
                shell_degree=degree,
                source_signature=source.source_cache_signature,
                evaluator_signature=interval_signature,
            )
        )
        transfer = certify_chapter5_wlc_degree_shell_source_transfer(
            center_shell=center,
            rectangle_signed_order_responses=rectangle_responses,
            low_energy_radius=source_proof.source_low_radius,
            high_energy_radius=source_proof.source_high_radius,
            source_rectangle_certified=True,
            exact_gaunt_transferred=(
                source.exact_gaunt_atlas.exact_retained_gaunt_transferred
            ),
            exact_source_generator_tube_transferred=(
                tube.exact_stationary_source_to_retained_generator_transferred
            ),
            generator_tube_signature=tube_signature,
        )
        centers.append(center)
        transfers.append(transfer)
        transferred_shells.append(
            apply_chapter5_wlc_degree_shell_source_transfer(
                center,
                transfer,
            )
        )
    every_interval_block = bool(
        all(block.closed for block in interval_atlas.response_blocks)
    )
    result = Chapter5WLCDegreeShellSourceTransferResult(
        maximum_degree=maximum,
        shell_degrees=shell_degrees,
        source_signature=source.source_cache_signature,
        source_low_radius=source_proof.source_low_radius,
        source_high_radius=source_proof.source_high_radius,
        generator_tube_signature=tube_signature,
        center_shells=tuple(centers),
        source_transfers=tuple(transfers),
        transferred_shells=tuple(transferred_shells),
        finite_source_closed=finite_source_closed,
        exact_gaunt_transferred=(
            source.exact_gaunt_atlas.exact_retained_gaunt_transferred
        ),
        source_rectangle_certified=True,
        source_generator_tube_transferred=(
            tube.exact_stationary_source_to_retained_generator_transferred
        ),
        every_interval_response_block_closed=every_interval_block,
        source_rectangle_transferred=bool(
            all(transfer.closed for transfer in transfers)
        ),
        remote_tail_enclosed=False,
        continuum_goldstone_quotient=False,
        continuum_coercivity=False,
        status="chapter5_wlc_degree_shell_source_transfer_closed",
    )
    if not result.closed:
        raise RuntimeError("degree shell source transfer did not close")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--maximum-degree",
        type=int,
        default=CHAPTER5_SHELL_TRANSFER_DEFAULT_MAXIMUM_DEGREE,
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    result_evaluator: Callable[
        [int],
        Chapter5WLCDegreeShellSourceTransferResult,
    ] = evaluate_chapter5_wlc_degree_shell_source_transfer,
) -> int:
    arguments = _parser().parse_args(argv)
    try:
        result = result_evaluator(arguments.maximum_degree)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=source_transfer_evaluation")
        print("check=failed: degree shell source transfer unavailable")
        return 1

    for transfer, shell in zip(
        result.source_transfers,
        result.transferred_shells,
    ):
        print(
            f"shell_degree={shell.shell_degree:d} "
            f"center_trace_upper={transfer.center_trace_upper:.15g} "
            f"rectangle_trace_upper={transfer.rectangle_trace_upper:.15g} "
            f"source_transfer_upper={transfer.source_transfer_upper:.15g} "
            f"closed={str(transfer.closed).lower()}"
        )
    print(f"maximum_degree={result.maximum_degree:d}")
    print(
        "shell_degrees="
        + ",".join(str(value) for value in result.shell_degrees)
    )
    print(f"source_signature={result.source_signature}")
    print(f"source_low_radius={result.source_low_radius:.12g}")
    print(f"source_high_radius={result.source_high_radius:.12g}")
    print(f"generator_tube_signature={result.generator_tube_signature}")
    print(
        "finite_source_closed="
        f"{str(result.finite_source_closed).lower()}"
    )
    print(
        "exact_gaunt_transferred="
        f"{str(result.exact_gaunt_transferred).lower()}"
    )
    print(
        "source_generator_tube_transferred="
        f"{str(result.source_generator_tube_transferred).lower()}"
    )
    print(
        "every_interval_response_block_closed="
        f"{str(result.every_interval_response_block_closed).lower()}"
    )
    print(
        "source_rectangle_transferred="
        f"{str(result.source_rectangle_transferred).lower()}"
    )
    print(
        f"remote_tail_enclosed={str(result.remote_tail_enclosed).lower()}"
    )
    print(
        "continuum_goldstone_quotient="
        f"{str(result.continuum_goldstone_quotient).lower()}"
    )
    print(
        f"continuum_coercivity={str(result.continuum_coercivity).lower()}"
    )
    inventory_closed = bool(
        result.inventory_closed
        and result.maximum_degree == arguments.maximum_degree
    )
    if not inventory_closed:
        print("first_failed_gate=source_transfer_inventory")
        print("check=failed: source transfer evidence is inconsistent")
        return 1
    if not result.claim_boundary_closed:
        print("first_failed_gate=claim_boundary")
        print("check=failed: source transfer was promoted beyond its evidence")
        return 1
    if not result.closed:
        print("first_failed_gate=source_transfer_summary")
        print("check=failed: source transfer summary stayed open")
        return 1
    print("check=passed: degree shells transferred over source rectangle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
