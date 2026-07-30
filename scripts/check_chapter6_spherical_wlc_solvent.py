#!/usr/bin/env python3
"""Reproduce exact-length full-sphere WLC explicit-solvent evidence."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis
from chromonic.chapter6_spherical_wlc_solvent import (
    chapter6_spherical_wlc_solvent_geometry,
    evaluate_chapter6_spherical_wlc_solvent_fractionation,
    evaluate_chapter6_spherical_wlc_solvent_isotropic_state,
    scan_chapter6_spherical_wlc_solvent_bracket,
    solve_chapter6_spherical_wlc_solvent_coexistence,
)


def _basis(maximum_degree: int):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    return chapter6_real_apolar_wlc_basis(maximum_degree, sphere)


def _case(maximum_degree: int, solvent_mu: float) -> dict[str, object]:
    basis = _basis(maximum_degree)
    geometry = chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1)
    scan = scan_chapter6_spherical_wlc_solvent_bracket(
        basis=basis,
        nematic_molecular_densities=np.array([24.0, 23.0]),
        beta=1.0,
        stacking_energy=0.0,
        geometry=geometry,
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=solvent_mu,
        phase_tolerance=2e-8,
    )
    if not scan.pressure_bracket_found:
        bounded = (
            scan.status
            == "pressure_bracket_not_found_on_stationary_samples"
        )
        return {
            "status": "bounded_no_bracket" if bounded else "verification_failed",
            "scan_status": scan.status,
            "valid_samples": len(scan.valid_points),
        }
    root = solve_chapter6_spherical_wlc_solvent_coexistence(
        scan,
        coexistence_tolerance=2e-8,
        phase_tolerance=1e-8,
    )
    if not root.converged:
        return {
            "status": "verification_failed",
            "root_status": root.status,
            "pressure_residual": root.result.pressure_residual,
        }
    isotropic = root.result.isotropic.state
    nematic = root.result.nematic.result.state
    fractionation = evaluate_chapter6_spherical_wlc_solvent_fractionation(
        root, np.arange(1, 301, dtype=int)
    )
    return {
        "status": "converged",
        "maximum_degree": maximum_degree,
        "solvent_reservoir_chemical_potential": solvent_mu,
        "isotropic_molecular_density": isotropic.target_molecular_density,
        "nematic_molecular_density": nematic.target_molecular_density,
        "isotropic_solvent_density": isotropic.solvent_density,
        "nematic_solvent_density": nematic.solvent_density,
        "isotropic_mean_length": isotropic.population.mean_length,
        "nematic_mean_length": nematic.population.mean_length,
        "mean_length_ratio": fractionation.mean_length_ratio,
        "nematic_order": nematic.second_rank_order_norm,
        "isotropic_tail": isotropic.population.tail_exponent,
        "nematic_tail": nematic.population.tail_exponent,
        "tail_enrichment_exponent": fractionation.tail_enrichment_exponent,
        "pressure_residual": root.result.pressure_residual,
        "multiplier_residual": root.result.multiplier_residual,
        "max_branch_signature_step": root.max_branch_signature_step,
    }


def _smoke() -> dict[str, object]:
    basis = _basis(4)
    state = evaluate_chapter6_spherical_wlc_solvent_isotropic_state(
        basis=basis,
        molecular_density=1.2,
        beta=1.0,
        stacking_energy=0.0,
        geometry=chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1),
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=-4.0,
    )
    if state.max_abs_residual >= 1e-9:
        raise RuntimeError("smoke scalar closure did not converge")
    return {
        "degree4": {"status": "smoke_passed"},
        "degree8": {"status": "skipped"},
        "reservoir_scan": {"status": "skipped"},
    }


def _report_has_failure(value: object) -> bool:
    if isinstance(value, dict):
        if value.get("status") == "verification_failed":
            return True
        return any(_report_has_failure(item) for item in value.values())
    if isinstance(value, list):
        return any(_report_has_failure(item) for item in value)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        report = _smoke()
    elif arguments.full:
        reservoir = {str(mu): _case(4, mu) for mu in (-6.0, -4.0, -2.0)}
        report = {
            "degree4": reservoir["-4.0"],
            "degree8": _case(8, -4.0),
            "reservoir_scan": {"status": "completed", "cases": reservoir},
        }
    else:
        report = {
            "degree4": _case(4, -4.0),
            "degree8": {"status": "skipped"},
            "reservoir_scan": {"status": "skipped"},
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    if _report_has_failure(report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
