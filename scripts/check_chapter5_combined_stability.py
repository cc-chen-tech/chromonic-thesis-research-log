"""Reproduce bounded Onsager--Maier--Saupe stability diagnostics."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np

from chromonic.chapter5_combined_stability import (
    CombinedAtlasRow,
    CombinedInteractionAtlas,
    CombinedInteractionControls,
    StabilityLabel,
    evaluate_combined_coexistence_stability,
    evaluate_combined_interaction_atlas,
    evaluate_combined_isotropic_stability,
    scan_combined_isotropic_spinodal,
)
from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCCoexistenceRoot,
    chapter6_real_apolar_wlc_basis,
)
from scripts.check_chapter6_spherical_wlc_axisymmetric_stability import (
    CHAPTER6_WLC_STABILITY_REFINEMENT,
    _solve_authoritative_source,
)


MODEL = {
    "beta": 1.0,
    "stacking_energy": 0.3,
    "persistence_length": 10.0,
    "orientation_independent_geometry": [0.0, 0.0],
}
CLAIMS = {
    "continuum_full_sphere": False,
    "finite_wavevector_stability": False,
    "global_phase_selection": False,
}
DEFAULT_JSON = Path("data/processed/chapter5-combined-stability/atlas.json")
DEFAULT_CSV = Path("data/processed/chapter5-combined-stability/atlas.csv")


@lru_cache(maxsize=None)
def _basis(maximum_degree: int):
    schedules = {4: (20, 48), 8: (24, 64), 12: (32, 96)}
    if maximum_degree not in schedules:
        raise ValueError("checker supports degrees 4, 8, and 12")
    polar, azimuth = schedules[maximum_degree]
    return chapter6_real_apolar_wlc_basis(
        maximum_degree,
        chapter6_full_sphere_quadrature(polar, azimuth),
    )


def _evaluate_isotropic_row(
    maximum_degree,
    controls,
    molecular_densities,
):
    basis = _basis(maximum_degree)
    bracket = scan_combined_isotropic_spinodal(
        basis=basis,
        molecular_densities=molecular_densities,
        controls=controls,
    )
    low_density = evaluate_combined_isotropic_stability(
        basis=basis,
        molecular_density=float(molecular_densities[0]),
        controls=controls,
    )
    label = (
        StabilityLabel.STABLE_ISOTROPIC
        if low_density.locally_stable
        else StabilityLabel.UNRESOLVED
    )
    coexistence = None
    if (
        len(molecular_densities) > 2
        and controls.onsager_scale == 0.7
        and controls.maier_saupe_strength == 0.4
    ):
        coexistence = _evaluate_authoritative_mixed_coexistence(maximum_degree)
        label = (
            StabilityLabel.CANDIDATE_COEXISTENCE
            if coexistence.coexistence_closed
            else StabilityLabel.UNRESOLVED
        )
    return CombinedAtlasRow(
        maximum_degree=maximum_degree,
        controls=controls,
        label=label,
        isotropic_spinodal_bracket=bracket,
        coexistence=coexistence,
        isotropic_reference=low_density,
    )


def _evaluate_authoritative_mixed_coexistence(maximum_degree: int):
    configs = {
        config.maximum_degree: config
        for config in CHAPTER6_WLC_STABILITY_REFINEMENT
    }
    if maximum_degree not in configs:
        raise ValueError("no authoritative mixed coexistence source at this cutoff")
    axisymmetric, _, residual = _solve_authoritative_source(
        configs[maximum_degree]
    )
    root = Chapter6SphericalWLCCoexistenceRoot(
        result=residual,
        pressure_residual_history=(float(residual.pressure_residual),),
        nematic_density_bracket_history=(),
        branch_signature_step_history=(),
        max_branch_signature_step=0.0,
        iterations=0,
        converged=bool(
            axisymmetric.converged
            and residual.max_abs_residual < 2e-8
            and residual.tails_normalizable
        ),
        status="authoritative_axisymmetric_coexistence_embedded",
    )
    return evaluate_combined_coexistence_stability(
        root=root,
        controls=CombinedInteractionControls(0.7, 0.4),
    )


def evaluate_default_atlas(mode: str) -> CombinedInteractionAtlas:
    if mode == "smoke":
        degrees = (4,)
        onsager = (0.7,)
        meanfield = (0.4,)
        densities = np.array([0.5, 1.0])
    elif mode == "full":
        degrees = (4, 8, 12)
        onsager = (0.0, 0.35, 0.7)
        meanfield = (0.0, 0.2, 0.4)
        densities = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    else:
        raise ValueError("mode must be smoke or full")
    return evaluate_combined_interaction_atlas(
        maximum_degrees=degrees,
        onsager_scales=onsager,
        maier_saupe_strengths=meanfield,
        molecular_densities=densities,
        row_evaluator=_evaluate_isotropic_row,
    )


def _optional_number(value: float):
    number = float(value)
    return number if np.isfinite(number) else None


def _row_record(row: CombinedAtlasRow) -> dict:
    bracket = row.isotropic_spinodal_bracket
    coexistence = row.coexistence
    isotropic = row.isotropic_reference
    coexistence_result = coexistence.root.result if coexistence is not None else None
    record = {
        "maximum_degree": row.maximum_degree,
        "onsager_scale": row.controls.onsager_scale,
        "maier_saupe_strength": row.controls.maier_saupe_strength,
        "label": row.label.value,
        "spinodal_bracket_found": bracket.bracket_found,
        "spinodal_lower_density": _optional_number(bracket.lower_density),
        "spinodal_upper_density": _optional_number(bracket.upper_density),
        "spinodal_lower_curvature": _optional_number(bracket.lower_curvature),
        "spinodal_upper_curvature": _optional_number(bracket.upper_curvature),
        "higher_mode_preempted": bracket.higher_mode_preempted,
        "minimum_sampled_higher_curvature": _optional_number(
            bracket.minimum_sampled_higher_curvature
        ),
        "reference_density": (
            _optional_number(isotropic.molecular_density)
            if isotropic is not None
            else None
        ),
        "p2_curvature": (
            _optional_number(isotropic.p2_curvature)
            if isotropic is not None
            else None
        ),
        "higher_degree_minimum": (
            _optional_number(isotropic.higher_degree_minimum)
            if isotropic is not None
            else None
        ),
        "hessian_step_difference": (
            _optional_number(isotropic.hessian_step_difference)
            if isotropic is not None
            else None
        ),
        "hessian_step_sign_consistent": bool(
            isotropic is not None and isotropic.hessian_step_sign_consistent
        ),
        "isotropic_locally_stable": bool(
            isotropic is not None and isotropic.locally_stable
        ),
        "onsager_softening": (
            _optional_number(isotropic.softening.onsager_softening)
            if isotropic is not None
            else None
        ),
        "maier_saupe_softening": (
            _optional_number(isotropic.softening.maier_saupe_softening)
            if isotropic is not None
            else None
        ),
        "maier_saupe_fraction": (
            _optional_number(isotropic.softening.maier_saupe_fraction)
            if isotropic is not None
            else None
        ),
        "coexistence_closed": bool(
            coexistence is not None and coexistence.coexistence_closed
        ),
        "coexistence_isotropic_density": (
            _optional_number(
                coexistence_result.isotropic.state.target_molecular_density
            )
            if coexistence_result is not None
            else None
        ),
        "coexistence_nematic_density": (
            _optional_number(
                coexistence_result.nematic.result.state.target_molecular_density
            )
            if coexistence_result is not None
            else None
        ),
        "coexistence_multiplier_residual": (
            _optional_number(coexistence_result.multiplier_residual)
            if coexistence_result is not None
            else None
        ),
        "coexistence_pressure_residual": (
            _optional_number(coexistence_result.pressure_residual)
            if coexistence_result is not None
            else None
        ),
        "nematic_order_parameter": (
            _optional_number(coexistence_result.nematic_order_parameter)
            if coexistence_result is not None
            else None
        ),
        "sampled_preferred": bool(
            coexistence_result is not None
            and coexistence_result.sampled_preferred
        ),
        "isotropic_pressure_derivative": (
            _optional_number(coexistence.isotropic_mechanical.fine_derivative)
            if coexistence is not None
            else None
        ),
        "nematic_minimum_curvature": (
            _optional_number(
                coexistence.nematic.fine_angular.minimum_nongoldstone_curvature
            )
            if coexistence is not None
            else None
        ),
        "nematic_angular_step_difference": (
            _optional_number(coexistence.nematic.angular_step_difference)
            if coexistence is not None
            else None
        ),
        "nematic_pressure_derivative": (
            _optional_number(coexistence.nematic.mechanical.fine_derivative)
            if coexistence is not None
            else None
        ),
        "finite_modal": row.finite_modal,
        "continuum_full_sphere": row.continuum_full_sphere,
        "finite_wavevector_stability": row.finite_wavevector_stability,
        "global_phase_selection": row.global_phase_selection,
    }
    return record


def _git_sha() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _write_artifacts(
    atlas: CombinedInteractionAtlas,
    json_path: Path,
    csv_path: Path,
) -> None:
    rows = [_row_record(row) for row in atlas.rows]
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "model": MODEL,
        "claims": CLAIMS,
        "finite_modal": atlas.finite_modal,
        "cutoff_labels_agree": atlas.cutoff_labels_agree,
        "rows": rows,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    fieldnames = list(rows[0]) if rows else ["maximum_degree"]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None, atlas_evaluator=evaluate_default_atlas) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    arguments = parser.parse_args(argv)

    atlas = atlas_evaluator(mode=arguments.mode)
    rows = [_row_record(row) for row in atlas.rows]
    for row in rows:
        print(
            "row "
            f"L={row['maximum_degree']} d={row['onsager_scale']:.6g} "
            f"U={row['maier_saupe_strength']:.6g} label={row['label']} "
            f"spinodal_bracket={int(row['spinodal_bracket_found'])} "
            f"coexistence={int(row['coexistence_closed'])}"
        )
    print(f"finite_modal={int(atlas.finite_modal)}")
    print(f"cutoff_labels_agree={int(atlas.cutoff_labels_agree)}")
    print("continuum_full_sphere=OPEN/NOT PROVED")
    print("finite_wavevector_stability=OPEN/NOT PROVED")
    print("global_phase_selection=OPEN/NOT PROVED")

    broad_claims_open = bool(
        not atlas.continuum_full_sphere
        and not atlas.finite_wavevector_stability
        and not atlas.global_phase_selection
    )
    if arguments.mode == "smoke":
        print("authoritative_atlas=SKIPPED/NOT RUN")
        passed = bool(atlas.finite_modal and broad_claims_open and rows)
        print(
            "check=passed: smoke validation only"
            if passed
            else "check=failed: smoke validation"
        )
        return 0 if passed else 1

    _write_artifacts(atlas, arguments.json, arguments.csv)
    passed = bool(
        atlas.finite_modal
        and atlas.cutoff_labels_agree
        and broad_claims_open
        and rows
    )
    print(
        "check=passed: finite-modal combined stability atlas closed"
        if passed
        else "check=failed: combined stability atlas gates did not close"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
