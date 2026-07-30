#!/usr/bin/env python3
"""Build deterministic evidence artifacts for the Chapter 5 minimal paper."""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATHS = (
    Path("data/spinodal.csv"),
    Path("data/fractionation.csv"),
    Path("data/parent-branch.csv"),
    Path("data/rigid-scaling.csv"),
    Path("figures/figure1-spinodal.svg"),
    Path("figures/figure2-fractionation.svg"),
    Path("figures/figure3-rigid-scaling.svg"),
)
CHAPTER5_COEXISTENCE_PERSISTENCE_GRID = (
    10.0,
    20.0,
    30.0,
    50.0,
    70.0,
    100.0,
    150.0,
    200.0,
    300.0,
)


@dataclass(frozen=True)
class SpinodalRow:
    persistence_length: float
    molecular_density: float
    geometric_ratio: float
    mean_length: float
    effective_susceptibility: float
    p2_gain: float
    high_stiffness_density: float
    rigid_limit_density: float
    relative_asymptotic_error: float
    leading_degree: int


@dataclass(frozen=True)
class FractionationRow:
    persistence_length: float
    maximum_degree: int
    isotropic_density: float
    nematic_density: float
    isotropic_mean_length: float
    nematic_mean_length: float
    mean_length_ratio: float
    isotropic_tail_exponent: float
    nematic_tail_exponent: float
    relative_tail_exponent: float
    first_enriched_length: int
    spectral_crossover_length: float
    predicted_crossover_length: float
    sampled_crossover_over_mean: float
    spectral_crossover_over_mean: float
    modal_error: float
    fractionation_modal_error: float
    transition_direction: str
    reconstruction_error: float


@dataclass(frozen=True)
class ParentBranchRow:
    persistence_length: float
    maximum_degree: int
    parent_density: float
    isotropic_density: float
    nematic_density: float
    isotropic_fraction: float
    nematic_fraction: float
    reconstructed_parent_density: float
    nematic_order_parameter: float
    isotropic_mean_length: float
    nematic_mean_length: float
    isotropic_tail_gap: float
    nematic_tail_gap: float
    phase_residual: float
    multiplier_residual: float
    pressure_residual: float
    lever_residual: float
    unified_residual: float
    modal_error: float
    transition_direction: str
    status: str


@dataclass(frozen=True)
class RigidScalingRow:
    persistence_length: float
    maximum_degree: int
    isotropic_density: float
    nematic_density: float
    nematic_mean_length: float
    order_parameter: float
    tail_gap: float
    modal_error: float
    scaled_density: float
    scaled_mean_length: float
    scaled_tail_gap: float
    scaled_order_defect: float
    tail_gap_times_mean: float
    transition_direction: str


@dataclass(frozen=True)
class BranchCertificateRow:
    persistence_length: float
    maximum_degree: int
    residual_norm: float
    minimum_singular_value: float
    condition_number: float
    jacobian_step_error: float
    angular_error: float
    isotropic_tail_gap: float
    nematic_tail_gap: float
    certified: bool


def _require_markers(text: str, markers: Sequence[str]) -> None:
    lines = set(text.splitlines())
    missing = [marker for marker in markers if marker not in lines]
    if missing:
        raise ValueError("authoritative pass gate is missing: " + ", ".join(missing))


def _table_lines(text: str, header: str, stop: Callable[[str], bool]) -> list[list[str]]:
    lines = text.splitlines()
    try:
        start = lines.index(header) + 1
    except ValueError as exc:
        raise ValueError(f"authoritative table header is missing: {header}") from exc
    rows: list[list[str]] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped or stop(stripped):
            break
        rows.append(stripped.split())
    if not rows:
        raise ValueError("authoritative table contains no rows")
    return rows


def _finite(values: Sequence[float], label: str) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{label} contains nonfinite values")


def _require_production_persistence_grid(
    rows: Sequence[object],
    label: str,
) -> None:
    observed = tuple(
        float(getattr(row, "persistence_length")) for row in rows
    )
    if observed != CHAPTER5_COEXISTENCE_PERSISTENCE_GRID:
        raise ValueError(
            f"{label} persistence grid must be exactly "
            f"{CHAPTER5_COEXISTENCE_PERSISTENCE_GRID}, got {observed}"
        )


def _metadata_float(text: str, key: str) -> float:
    prefix = key + "="
    matches = [
        token[len(prefix) :]
        for line in text.splitlines()
        for token in line.split()
        if token.startswith(prefix)
    ]
    if len(matches) != 1:
        raise ValueError(f"authoritative metadata must contain one {key}")
    value = float(matches[0])
    _finite([value], key)
    return value


def validate_q0_continuum_output(text: str) -> None:
    """Require finite closure and the deliberately open continuum verdict."""

    _require_markers(
        text,
        (
            "finite_q0_rows_closed=true",
            "missing_enclosures=finite_interval,source,high_tail,low_block,goldstone_quotient",
            "continuum_q0_coercivity=false",
            "continuum_status=continuum_coercivity_open",
            "check=passed: Chapter 5 q=0 finite Fredholm rows closed; continuum open",
        ),
    )


def validate_wavevector_identifiability_output(text: str) -> None:
    """Require both spatial completions and the fail-closed model verdict."""

    _require_markers(
        text,
        (
            "same_q_zero_hessian=true",
            "gaussian_extension_stable_all_q=true",
            "slab_extension_negative_mode=true",
            "parallel_perpendicular_oblique_scanned=true",
            "missing_kernel_fails_closed=true",
            "finite_q_stability_identified=false",
            "check=passed: finite-q stability is not identified by the homogeneous model",
        ),
    )


def validate_distinct_high_center_output(text: str) -> None:
    """Require the locked P14/P16 center result and its open boundaries."""

    _require_markers(
        text,
        (
            "high_degrees=14,16",
            "completed_directions=21/21",
            "every_direction_jet_closed=true",
            "exact_infinite_length=true",
            "prerequisite_same_high_sectors_closed=true",
            "distinct_high_sector_certified=true",
            "only_p14_p16_pair_enclosed=true",
            "uniform_all_degree_comparison=false",
            "full_p2468_ball_enclosed=false",
            "continuum_source_enclosed=false",
            "continuum_coercivity=false",
            "check=passed: exact-in-length P14/P16 distinct-high center sector certified",
        ),
    )
    bound = _metadata_float(text, "distinct_high_frobenius_upper")
    target = _metadata_float(text, "distinct_high_sector_target")
    if bound < 0.0 or target <= 0.0 or bound >= target:
        raise ValueError("distinct-high center bound does not close its target")


def parse_bifurcation_output(text: str) -> tuple[SpinodalRow, ...]:
    _require_markers(
        text,
        (
            "leading_p2=true",
            "spinodal_residuals_closed=true",
            "length_cutoff_closed=true",
            "rigid_equation_closed=true",
            "check=passed",
        ),
    )
    header = (
        "lp rho_spinodal ratio mean_length chi_bar p2_gain "
        "rho_high_stiffness relative_asymptotic_error leading_degree"
    )
    tokens = _table_lines(text, header, lambda line: line.startswith("lp Lmax "))
    rigid_limit_density = _metadata_float(text, "rigid_rho")
    if rigid_limit_density <= 0.0:
        raise ValueError("rigid-limit spinodal density must be positive")
    rows = []
    for values in tokens:
        if len(values) != 9:
            raise ValueError("spinodal row must contain 9 columns")
        numeric = [float(value) for value in values[:8]]
        _finite(numeric, "spinodal row")
        row = SpinodalRow(
            persistence_length=numeric[0],
            molecular_density=numeric[1],
            geometric_ratio=numeric[2],
            mean_length=numeric[3],
            effective_susceptibility=numeric[4],
            p2_gain=numeric[5],
            high_stiffness_density=numeric[6],
            rigid_limit_density=rigid_limit_density,
            relative_asymptotic_error=numeric[7],
            leading_degree=int(values[8]),
        )
        if (
            row.persistence_length <= 0.0
            or row.molecular_density <= 0.0
            or not 0.0 < row.geometric_ratio < 1.0
            or row.mean_length <= 0.0
            or row.effective_susceptibility <= 0.0
            or row.high_stiffness_density <= 0.0
            or row.leading_degree != 2
        ):
            raise ValueError("spinodal row violates the leading-P2 contract")
        rows.append(row)
    return tuple(rows)


def parse_fractionation_output(text: str) -> tuple[FractionationRow, ...]:
    _require_markers(
        text,
        (
            "finite_roots=true",
            "tails_normalizable=true",
            "physical_crossings=true",
            "modal_cutoff_converged=true",
            "fractionation_modal_converged=true",
            "reconstruction_closed=true",
            "relative_enrichment=true",
            "crossover_scale_separation=true",
            "mean_ratio_exponent=true",
            "exponent_improvement=true",
            "relative_tail_approach=true",
            "parent_branch_closed=true",
            "prefactors_converged=false",
            "check=passed: mean-ratio exponent converged; crossover scale separation verified",
        ),
    )
    header = (
        "lp degree rho_I rho_N mean_I mean_N mean_ratio tail_I tail_N "
        "relative_tail sampled_crossover spectral_crossover predicted_crossover "
        "sampled_over_mean spectral_over_mean modal_error fractionation_modal_error "
        "crossing reconstruction"
    )
    tokens = _table_lines(text, header, lambda line: line.startswith("window="))
    rows = []
    for values in tokens:
        if len(values) != 19:
            raise ValueError("fractionation row must contain 19 columns")
        numeric = [
            float(values[index])
            for index in (*range(0, 10), *range(11, 17))
        ]
        _finite(numeric + [float(values[18])], "fractionation row")
        row = FractionationRow(
            persistence_length=float(values[0]),
            maximum_degree=int(values[1]),
            isotropic_density=float(values[2]),
            nematic_density=float(values[3]),
            isotropic_mean_length=float(values[4]),
            nematic_mean_length=float(values[5]),
            mean_length_ratio=float(values[6]),
            isotropic_tail_exponent=float(values[7]),
            nematic_tail_exponent=float(values[8]),
            relative_tail_exponent=float(values[9]),
            first_enriched_length=int(values[10]),
            spectral_crossover_length=float(values[11]),
            predicted_crossover_length=float(values[12]),
            sampled_crossover_over_mean=float(values[13]),
            spectral_crossover_over_mean=float(values[14]),
            modal_error=float(values[15]),
            fractionation_modal_error=float(values[16]),
            transition_direction=values[17],
            reconstruction_error=float(values[18]),
        )
        if row.relative_tail_exponent <= 0.0:
            raise ValueError("fractionation tail enrichment must be positive")
        if row.isotropic_tail_exponent >= 0.0 or row.nematic_tail_exponent >= 0.0:
            raise ValueError("fractionation phase tails must be normalizable")
        if row.transition_direction != "isotropic_to_nematic":
            raise ValueError("fractionation transition direction is nonphysical")
        if (
            row.persistence_length <= 0.0
            or row.maximum_degree <= 0
            or row.maximum_degree % 2 != 0
            or row.isotropic_density <= 0.0
            or row.nematic_density <= 0.0
            or row.isotropic_mean_length <= 0.0
            or row.nematic_mean_length <= 0.0
            or row.mean_length_ratio <= 0.0
            or row.first_enriched_length < 1
            or row.spectral_crossover_length <= 0.0
            or row.predicted_crossover_length <= 0.0
            or row.modal_error < 0.0
            or row.fractionation_modal_error < 0.0
            or row.reconstruction_error < 0.0
        ):
            raise ValueError("fractionation row violates physical semantics")
        rows.append(row)
    return tuple(rows)


def parse_parent_branch_output(text: str) -> tuple[ParentBranchRow, ...]:
    """Parse the fixed-parent table emitted by the fractionation checker."""

    _require_markers(
        text,
        (
            "finite_roots=true",
            "tails_normalizable=true",
            "physical_crossings=true",
            "modal_cutoff_converged=true",
            "parent_branch_closed=true",
            "check=passed: mean-ratio exponent converged; crossover scale separation verified",
        ),
    )
    header = (
        "parent_lp parent_degree parent_rho0 parent_rho_I parent_rho_N "
        "phi_I phi_N reconstructed_parent parent_S_N parent_mean_I "
        "parent_mean_N parent_tail_I parent_tail_N parent_phase_residual "
        "parent_multiplier_residual parent_pressure_residual "
        "parent_lever_residual parent_unified_residual parent_modal_error "
        "parent_crossing parent_status"
    )
    tokens = _table_lines(text, header, lambda line: line.startswith("lp degree "))
    rows = []
    for values in tokens:
        if len(values) != 21:
            raise ValueError("parent-branch row must contain 21 columns")
        numeric = [float(value) for value in values[:19]]
        _finite(numeric, "parent-branch row")
        row = ParentBranchRow(
            persistence_length=float(values[0]),
            maximum_degree=int(values[1]),
            parent_density=float(values[2]),
            isotropic_density=float(values[3]),
            nematic_density=float(values[4]),
            isotropic_fraction=float(values[5]),
            nematic_fraction=float(values[6]),
            reconstructed_parent_density=float(values[7]),
            nematic_order_parameter=float(values[8]),
            isotropic_mean_length=float(values[9]),
            nematic_mean_length=float(values[10]),
            isotropic_tail_gap=float(values[11]),
            nematic_tail_gap=float(values[12]),
            phase_residual=float(values[13]),
            multiplier_residual=float(values[14]),
            pressure_residual=float(values[15]),
            lever_residual=float(values[16]),
            unified_residual=float(values[17]),
            modal_error=float(values[18]),
            transition_direction=values[19],
            status=values[20],
        )
        density_scale = max(
            1.0,
            abs(row.parent_density),
            abs(row.reconstructed_parent_density),
        )
        if (
            row.persistence_length <= 0.0
            or row.maximum_degree <= 0
            or row.maximum_degree % 2 != 0
            or not row.isotropic_density < row.parent_density < row.nematic_density
            or not 0.0 < row.isotropic_fraction < 1.0
            or not 0.0 < row.nematic_fraction < 1.0
            or abs(row.isotropic_fraction + row.nematic_fraction - 1.0) > 1e-10
            or abs(row.reconstructed_parent_density - row.parent_density)
            > 1e-10 * density_scale
            or not 0.0 < row.nematic_order_parameter < 1.0
            or row.isotropic_mean_length <= 0.0
            or row.nematic_mean_length <= 0.0
            or row.isotropic_tail_gap <= 0.0
            or row.nematic_tail_gap <= 0.0
            or abs(row.lever_residual) > 1e-10 * density_scale
            or row.unified_residual < 0.0
            or row.unified_residual > 2e-5
            or row.modal_error < 0.0
            or row.modal_error >= 5e-4
            or row.transition_direction != "isotropic_to_nematic"
            or row.status
            != "chapter5_wlc_infinite_parent_branch_point_closed"
        ):
            raise ValueError("parent-branch row violates the closed lever contract")
        rows.append(row)
    return tuple(rows)


def parse_rigid_output(text: str) -> tuple[RigidScalingRow, ...]:
    _require_markers(
        text,
        (
            "finite_roots=true",
            "tails_normalizable=true",
            "physical_crossings=true",
            "modal_cutoff_converged=true",
            "high_window_exponents=true",
            "exponent_improvement=true",
            "pointwise_regularization=true",
            "prescribed_angular_schedule_grows=true",
            "prefactors_converged=false",
            "check=passed: exponents converged; prefactors remain preasymptotic",
        ),
    )
    header = (
        "lp degree rho_I rho_N mean_N S_N delta modal_error rho_scaled "
        "mean_scaled delta_scaled defect_scaled delta_mean crossing"
    )
    tokens = _table_lines(text, header, lambda line: line.startswith("window="))
    selected: dict[float, RigidScalingRow] = {}
    for values in tokens:
        if len(values) != 14:
            raise ValueError("rigid row must contain 14 columns")
        numeric = [float(values[index]) for index in (0, *range(2, 13))]
        _finite(numeric, "rigid row")
        row = RigidScalingRow(
            persistence_length=float(values[0]),
            maximum_degree=int(values[1]),
            isotropic_density=float(values[2]),
            nematic_density=float(values[3]),
            nematic_mean_length=float(values[4]),
            order_parameter=float(values[5]),
            tail_gap=float(values[6]),
            modal_error=float(values[7]),
            scaled_density=float(values[8]),
            scaled_mean_length=float(values[9]),
            scaled_tail_gap=float(values[10]),
            scaled_order_defect=float(values[11]),
            tail_gap_times_mean=float(values[12]),
            transition_direction=values[13],
        )
        if row.tail_gap <= 0.0:
            raise ValueError("rigid tail gap must be positive")
        if row.transition_direction != "isotropic_to_nematic":
            raise ValueError("rigid transition direction is nonphysical")
        if (
            row.persistence_length <= 0.0
            or row.maximum_degree <= 0
            or row.maximum_degree % 2 != 0
            or row.isotropic_density <= 0.0
            or row.nematic_density <= 0.0
            or row.nematic_mean_length <= 0.0
            or not 0.0 < row.order_parameter < 1.0
            or row.modal_error < 0.0
            or row.scaled_density <= 0.0
            or row.scaled_mean_length <= 0.0
            or row.scaled_tail_gap <= 0.0
            or row.scaled_order_defect <= 0.0
            or row.tail_gap_times_mean <= 0.0
        ):
            raise ValueError("rigid row violates physical semantics")
        previous = selected.get(row.persistence_length)
        if previous is None or row.maximum_degree > previous.maximum_degree:
            selected[row.persistence_length] = row
    return tuple(selected[key] for key in sorted(selected))


def validate_common_tangent_output(text: str) -> None:
    """Require every finite-amplitude theorem-domain and identity gate."""

    _require_markers(
        text,
        (
            "constrained_modes_closed=true",
            "stable_jacobian_invertible=true",
            "constrained_p2_response_nonzero=true",
            "amplitude_stationary=true",
            "multiplier_equal=true",
            "pressure_equal=true",
            "common_tangent_closed=true",
            "tails_normalizable=true",
            "check=passed",
        ),
    )
    minimum_singular_value = _metadata_float(
        text,
        "stable_jacobian_min_singular_value",
    )
    condition_number = _metadata_float(
        text,
        "stable_jacobian_condition_number",
    )
    constrained_response = _metadata_float(
        text,
        "constrained_p2_mode_response",
    )
    if minimum_singular_value <= 0.0:
        raise ValueError("stable common-tangent Jacobian must be invertible")
    if condition_number < 1.0:
        raise ValueError("stable common-tangent condition number is invalid")
    if constrained_response == 0.0:
        raise ValueError("constrained P2 response must be nonzero")


def validate_branch_certificate_output(
    text: str,
) -> tuple[BranchCertificateRow, ...]:
    """Validate pointwise roots and the explicit fail-closed global result."""

    _require_markers(
        text,
        (
            "finite_roots=true",
            "local_points_certified=true",
            "sampled_atlas_geometrically_covered=true",
            "uniform_local_uniqueness=false",
            "local_claim_fail_closed=true",
            "bounded_multistart_finds_physical_candidates=true",
            "bounded_arithmetic=float64_diagnostic",
            "bounded_search_coordinate_box="
            "rho_I:[1,2.2],rho_N:[2,3.5],w2:[-3,-0.05],"
            "higher_w:[-1,1],lambda:[0.05,5]",
            "bounded_physical_filter="
            "S_N:[0.3,0.999),tail_gap:[0.02,inf)",
            "bounded_distinct_branch_count_available=false",
            "bounded_extra_branches=unavailable",
            "bounded_interval_extension_available=false",
            "bounded_global_uniqueness=false",
            "bounded_claim_fail_closed=true",
            "check=passed: sampled local roots certified; uniform and bounded claims fail closed",
        ),
    )
    header = (
        "lp degree residual sigma_min condition jacobian_step_error "
        "angular_error tail_I_gap tail_N_gap certified"
    )
    tokens = _table_lines(
        text,
        header,
        lambda line: line.startswith("atlas_minimum_overlap="),
    )
    rows = []
    for values in tokens:
        if len(values) != 10:
            raise ValueError("branch-certificate row must contain 10 columns")
        numeric = [float(value) for value in values[:9]]
        _finite(numeric, "branch-certificate row")
        certified = values[9].lower() == "true"
        row = BranchCertificateRow(
            persistence_length=numeric[0],
            maximum_degree=int(values[1]),
            residual_norm=numeric[2],
            minimum_singular_value=numeric[3],
            condition_number=numeric[4],
            jacobian_step_error=numeric[5],
            angular_error=numeric[6],
            isotropic_tail_gap=numeric[7],
            nematic_tail_gap=numeric[8],
            certified=certified,
        )
        if (
            row.persistence_length <= 0.0
            or row.maximum_degree <= 0
            or row.maximum_degree % 2 != 0
            or row.residual_norm < 0.0
            or row.minimum_singular_value <= 0.0
            or row.condition_number < 1.0
            or row.jacobian_step_error < 0.0
            or row.angular_error < 0.0
            or row.isotropic_tail_gap <= 0.0
            or row.nematic_tail_gap <= 0.0
            or not row.certified
        ):
            raise ValueError("branch-certificate row violates local-root semantics")
        rows.append(row)
    return tuple(rows)


def _format(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _write_csv(path: Path, rows: Sequence[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dictionaries = [asdict(row) for row in rows]
    if not dictionaries:
        raise ValueError("cannot write an empty evidence table")
    with path.open("w", encoding="ascii", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(dictionaries[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in dictionaries:
            writer.writerow({key: _format(value) for key, value in row.items()})


def _scale(values: Sequence[float], lower: float, upper: float, log: bool = False):
    transformed = [math.log10(value) if log else value for value in values]
    minimum = min(transformed)
    maximum = max(transformed)
    if math.isclose(minimum, maximum):
        minimum -= 0.5
        maximum += 0.5
    padding = 0.08 * (maximum - minimum)
    minimum -= padding
    maximum += padding

    def convert(value: float) -> float:
        item = math.log10(value) if log else value
        return lower + (item - minimum) * (upper - lower) / (maximum - minimum)

    return convert, minimum, maximum


def _text(x: float, y: float, value: str, size: int = 13, anchor: str = "start") -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" fill="#1d2733">'
        f"{escape(value)}</text>"
    )


def _panel(
    x: Sequence[float],
    series: Sequence[tuple[str, Sequence[float], str]],
    box: tuple[float, float, float, float],
    title: str,
    x_label: str,
    y_label: str,
    annotations: Sequence[str] | None = None,
) -> list[str]:
    left, top, width, height = box
    plot_left = left + 58
    plot_top = top + 35
    plot_width = width - 78
    plot_height = height - 88
    all_y = [value for _, values, _ in series for value in values]
    x_scale, x_min, x_max = _scale(x, plot_left, plot_left + plot_width, log=True)
    y_scale, y_min, y_max = _scale(all_y, plot_top + plot_height, plot_top)
    elements = [
        f'<rect x="{left:.2f}" y="{top:.2f}" width="{width:.2f}" height="{height:.2f}" fill="#ffffff" stroke="#cad2da"/>',
        _text(left + width / 2, top + 22, title, 15, "middle"),
        f'<line x1="{plot_left:.2f}" y1="{plot_top + plot_height:.2f}" x2="{plot_left + plot_width:.2f}" y2="{plot_top + plot_height:.2f}" stroke="#344454"/>',
        f'<line x1="{plot_left:.2f}" y1="{plot_top:.2f}" x2="{plot_left:.2f}" y2="{plot_top + plot_height:.2f}" stroke="#344454"/>',
        _text(plot_left + plot_width / 2, top + height - 12, x_label, 12, "middle"),
        _text(left + 9, top + 18, y_label, 11),
        _text(plot_left, plot_top + plot_height + 18, f"10^{x_min:.2g}", 10, "middle"),
        _text(plot_left + plot_width, plot_top + plot_height + 18, f"10^{x_max:.2g}", 10, "middle"),
        _text(plot_left - 8, plot_top + plot_height, f"{y_min:.3g}", 10, "end"),
        _text(plot_left - 8, plot_top + 4, f"{y_max:.3g}", 10, "end"),
    ]
    for series_index, (label, values, color) in enumerate(series):
        points = [(x_scale(x_value), y_scale(y_value)) for x_value, y_value in zip(x, values)]
        path = " ".join(
            ("M" if index == 0 else "L") + f" {px:.2f} {py:.2f}"
            for index, (px, py) in enumerate(points)
        )
        elements.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for index, (px, py) in enumerate(points):
            elements.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.4" fill="{color}"/>')
            if annotations and series_index == 0:
                elements.append(_text(px + 5, py - 6, annotations[index], 9))
        legend_y = plot_top + 12 + 17 * series_index
        elements.append(f'<line x1="{plot_left + 8:.2f}" y1="{legend_y:.2f}" x2="{plot_left + 28:.2f}" y2="{legend_y:.2f}" stroke="{color}" stroke-width="2.2"/>')
        elements.append(_text(plot_left + 34, legend_y + 4, label, 10))
    return elements


def _svg(elements: Sequence[str], caption: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="600" viewBox="0 0 960 600">\n'
        '<rect width="960" height="600" fill="#f5f7f9"/>\n'
        + "\n".join(elements)
        + "\n"
        + _text(480, 582, caption, 12, "middle")
        + "\n</svg>\n"
    )


def _write_svg(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="ascii")


def render_paper_artifacts(
    spinodal: Sequence[SpinodalRow],
    fractionation: Sequence[FractionationRow],
    parent_branch: Sequence[ParentBranchRow],
    rigid: Sequence[RigidScalingRow],
    output_root: Path,
) -> None:
    root = Path(output_root)
    _write_csv(root / "data/spinodal.csv", spinodal)
    _write_csv(root / "data/fractionation.csv", fractionation)
    _write_csv(root / "data/parent-branch.csv", parent_branch)
    _write_csv(root / "data/rigid-scaling.csv", rigid)

    spinodal_x = [row.persistence_length for row in spinodal]
    figure1 = _svg(
        _panel(
            spinodal_x,
            (
                ("exact all-length sum", [row.molecular_density for row in spinodal], "#006d77"),
                ("high-stiffness law", [row.high_stiffness_density for row in spinodal], "#c44536"),
                ("rigid limit", [row.rigid_limit_density for row in spinodal], "#3b4a5a"),
            ),
            (35, 28, 890, 520),
            "Flexibility-renormalized isotropic P2 threshold",
            "persistence length l_p (log scale)",
            "molecular density",
        ),
        "Computed endpoints; connecting lines are guides, not material fits.",
    )
    _write_svg(root / "figures/figure1-spinodal.svg", figure1)

    fractionation_x = [row.persistence_length for row in fractionation]
    figure2_elements = []
    figure2_elements.extend(
        _panel(
            fractionation_x,
            (("<n>_N / <n>_I", [row.mean_length_ratio for row in fractionation], "#006d77"),),
            (25, 28, 445, 520),
            "Mean-length fractionation",
            "persistence length l_p (log scale)",
            "ratio",
            [f"n*={row.first_enriched_length}" for row in fractionation],
        )
    )
    figure2_elements.extend(
        _panel(
            fractionation_x,
            (("Delta t", [row.relative_tail_exponent for row in fractionation], "#c44536"),),
            (490, 28, 445, 520),
            "Positive asymptotic enrichment slope",
            "persistence length l_p (log scale)",
            "tail-exponent difference",
        )
    )
    _write_svg(
        root / "figures/figure2-fractionation.svg",
        _svg(
            figure2_elements,
            "Computed endpoints; n* is the first enriched integer length, not a fit.",
        ),
    )

    rigid_x = [row.persistence_length for row in rigid]
    rigid_specs = (
        ("rho_N / l_p^0.2", [row.scaled_density for row in rigid], "#006d77"),
        ("<n>_N / l_p^0.5", [row.scaled_mean_length for row in rigid], "#7a5195"),
        ("tau l_p^0.5", [row.scaled_tail_gap for row in rigid], "#c44536"),
        ("(1-S_N) l_p^0.8", [row.scaled_order_defect for row in rigid], "#d08c00"),
    )
    boxes = ((25, 25, 445, 255), (490, 25, 445, 255), (25, 295, 445, 255), (490, 295, 445, 255))
    figure3_elements = []
    for (title, values, color), box in zip(rigid_specs, boxes):
        figure3_elements.extend(
            _panel(
                rigid_x,
                ((title, values, color),),
                box,
                title,
                "l_p (log scale)",
                "scaled value",
            )
        )
    _write_svg(
        root / "figures/figure3-rigid-scaling.svg",
        _svg(
            figure3_elements,
            "Computed endpoints rescaled by derived powers; no exponent is fitted here.",
        ),
    )


def _run_checker(script_name: str, *script_arguments: str) -> str:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(PROJECT_ROOT / "src"), str(PROJECT_ROOT))
    )
    environment["PYTHONWARNINGS"] = "error"
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / script_name),
            *script_arguments,
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{script_name} failed with exit {completed.returncode}:\n"
            + completed.stdout
            + completed.stderr
        )
    return completed.stdout


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "paper/chapter5-minimal",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bifurcation-output", type=Path)
    parser.add_argument("--fractionation-output", type=Path)
    parser.add_argument("--rigid-output", type=Path)
    parser.add_argument("--common-tangent-output", type=Path)
    parser.add_argument("--branch-certificate-output", type=Path)
    parser.add_argument("--q0-continuum-output", type=Path)
    parser.add_argument("--wavevector-output", type=Path)
    parser.add_argument("--distinct-high-center-output", type=Path)
    return parser.parse_args(argv)


def _read_or_run(
    path: Path | None,
    script_name: str,
    *script_arguments: str,
) -> str:
    return (
        path.read_text(encoding="utf-8")
        if path is not None
        else _run_checker(script_name, *script_arguments)
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    supplied = (
        arguments.bifurcation_output,
        arguments.fractionation_output,
        arguments.rigid_output,
        arguments.common_tangent_output,
        arguments.branch_certificate_output,
        arguments.q0_continuum_output,
        arguments.wavevector_output,
        arguments.distinct_high_center_output,
    )
    if any(value is not None for value in supplied) and not all(
        value is not None for value in supplied
    ):
        raise ValueError("all eight injected checker outputs must be supplied")
    spinodal = parse_bifurcation_output(
        _read_or_run(
            arguments.bifurcation_output,
            "check_chapter5_wlc_bifurcation.py",
        )
    )
    fractionation_output = _read_or_run(
        arguments.fractionation_output,
        "check_chapter5_wlc_infinite_fractionation.py",
    )
    fractionation = parse_fractionation_output(fractionation_output)
    parent_branch = parse_parent_branch_output(fractionation_output)
    rigid = parse_rigid_output(
        _read_or_run(
            arguments.rigid_output,
            "check_chapter5_wlc_infinite_rigid_limit.py",
        )
    )
    validate_common_tangent_output(
        _read_or_run(
            arguments.common_tangent_output,
            "check_chapter5_wlc_infinite_common_tangent.py",
        )
    )
    branch_certificates = validate_branch_certificate_output(
        _read_or_run(
            arguments.branch_certificate_output,
            "check_chapter5_wlc_branch_certificates.py",
        )
    )
    validate_q0_continuum_output(
        _read_or_run(
            arguments.q0_continuum_output,
            "check_chapter5_wlc_q0_fredholm.py",
        )
    )
    validate_wavevector_identifiability_output(
        _read_or_run(
            arguments.wavevector_output,
            "check_chapter5_wlc_wavevector_identifiability.py",
        )
    )
    validate_distinct_high_center_output(
        _read_or_run(
            arguments.distinct_high_center_output,
            "check_chapter5_wlc_p14_p16_distinct_center.py",
            "--mode",
            "full",
        )
    )
    if (
        len(spinodal) != 8
        or len(fractionation) != 9
        or len(parent_branch) != 9
        or len(rigid) != 9
        or len(branch_certificates) != 9
    ):
        raise ValueError(
            "production endpoint counts must be exactly 8, 9, 9, 9, and 9"
        )
    _require_production_persistence_grid(
        fractionation,
        "fractionation",
    )
    _require_production_persistence_grid(parent_branch, "parent branch")
    _require_production_persistence_grid(rigid, "rigid scaling")
    _require_production_persistence_grid(
        branch_certificates,
        "branch certificates",
    )
    if arguments.check:
        with tempfile.TemporaryDirectory(prefix="chapter5-paper-") as temporary:
            candidate = Path(temporary)
            render_paper_artifacts(
                spinodal,
                fractionation,
                parent_branch,
                rigid,
                candidate,
            )
            mismatches = [
                str(relative)
                for relative in ARTIFACT_PATHS
                if not (arguments.output_root / relative).is_file()
                or (arguments.output_root / relative).read_bytes()
                != (candidate / relative).read_bytes()
            ]
        if mismatches:
            raise SystemExit("artifact mismatch: " + ", ".join(mismatches))
        print("check=passed: Chapter 5 paper artifacts are deterministic and current")
        return 0
    render_paper_artifacts(
        spinodal,
        fractionation,
        parent_branch,
        rigid,
        arguments.output_root,
    )
    print(
        f"built={len(ARTIFACT_PATHS)} spinodal_rows={len(spinodal)} "
        f"fractionation_rows={len(fractionation)} "
        f"parent_branch_rows={len(parent_branch)} rigid_rows={len(rigid)} "
        f"branch_certificate_rows={len(branch_certificates)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
