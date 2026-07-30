"""Reproduce full-sphere annealed WLC coexistence and bounded claims."""

from __future__ import annotations

import argparse

import numpy as np

from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    chapter6_spherical_wlc_geometry,
    evaluate_chapter6_spherical_wlc_length_fractionation,
    evaluate_chapter6_spherical_wlc_lever_rule,
    scan_chapter6_spherical_wlc_coexistence_bracket,
    solve_chapter6_spherical_wlc_coexistence,
)


def _zero_endcap_binodal(maximum_degree: int):
    if maximum_degree == 4:
        sphere = chapter6_full_sphere_quadrature(20, 48)
        densities = np.array([2.3, 2.1])
    elif maximum_degree == 8:
        sphere = chapter6_full_sphere_quadrature(24, 64)
        densities = np.array([2.8, 2.6])
    else:
        raise ValueError("checker supports degree 4 or 8")
    basis = chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
    scan = scan_chapter6_spherical_wlc_coexistence_bracket(
        basis=basis,
        nematic_molecular_densities=densities,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
    )
    if not scan.pressure_bracket_found:
        raise RuntimeError(
            f"degree-{maximum_degree} pressure bracket was not found"
        )
    return solve_chapter6_spherical_wlc_coexistence(
        scan=scan,
        coexistence_tolerance=2e-8,
        phase_tolerance=1e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=60,
    )


def _finite_geometry_scan(diameter: float):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    return scan_chapter6_spherical_wlc_coexistence_bracket(
        basis=basis,
        nematic_molecular_densities=np.array([0.7, 0.5]),
        beta=1.0,
        stacking_energy=0.4,
        geometry=chapter6_spherical_wlc_geometry(diameter),
        persistence_length=10.0,
        maier_saupe_strength=10.0,
        seed_concentration=12.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="skip the expensive degree-8 and diameter-family reruns",
    )
    arguments = parser.parse_args()

    degree4 = _zero_endcap_binodal(4)
    degree4_result = degree4.result
    degree4_isotropic = degree4_result.isotropic.state.target_molecular_density
    degree4_nematic = (
        degree4_result.nematic.result.state.target_molecular_density
    )
    degree4_error = max(
        abs(degree4_isotropic - 1.66925449),
        abs(degree4_nematic - 2.26104370),
    )
    coexistence_gates = bool(
        degree4.converged
        and degree4_result.max_abs_residual < 2e-8
        and degree4_result.sampled_preferred
        and degree4_result.tested_local_minimum
        and degree4_result.tails_normalizable
    )

    fractionation = evaluate_chapter6_spherical_wlc_length_fractionation(
        degree4,
        np.arange(1, 201),
    )
    fractionation_gate = bool(
        max(
            fractionation.isotropic_aggregate_reconstruction_error,
            fractionation.nematic_aggregate_reconstruction_error,
            fractionation.isotropic_molecular_reconstruction_error,
            fractionation.nematic_molecular_reconstruction_error,
        )
        < 2e-12
        and fractionation.mean_length_ratio > 1.0
        and fractionation.tail_enrichment_exponent > 0.0
    )
    parent = 0.5 * (degree4_isotropic + degree4_nematic)
    lever = evaluate_chapter6_spherical_wlc_lever_rule(degree4, parent)
    lever_gate = bool(
        abs(lever.nematic_volume_fraction - 0.5) < 1e-14
        and lever.reconstruction_error < 1e-14
    )

    if arguments.quick:
        degree8 = None
        degree8_error = np.nan
        modal_drift = np.nan
        diameters = (0.05,)
    else:
        degree8 = _zero_endcap_binodal(8)
        degree8_result = degree8.result
        degree8_error = max(
            abs(
                degree8_result.isotropic.state.target_molecular_density
                - 1.62590866
            ),
            abs(
                degree8_result.nematic.result.state.target_molecular_density
                - 2.72734998
            ),
        )
        modal_drift = max(
            abs(
                degree8_result.isotropic.state.target_molecular_density
                - degree4_isotropic
            ),
            abs(
                degree8_result.nematic.result.state.target_molecular_density
                - degree4_nematic
            ),
        )
        diameters = (0.03, 0.05, 0.08)

    finite_scans = tuple(_finite_geometry_scan(value) for value in diameters)
    finite_bounded = bool(
        all(
            not scan.pressure_bracket_found
            and scan.status
            == "pressure_bracket_not_found_on_stationary_samples"
            and len(scan.valid_points) == len(scan.points)
            and all(
                point.residual is not None
                and point.residual.pressure_residual > 0.0
                for point in scan.points
            )
            for scan in finite_scans
        )
    )

    degree4_gate = degree4_error < 3e-6
    degree8_gate = bool(
        arguments.quick
        or (
            degree8 is not None
            and degree8.converged
            and degree8_error < 3e-6
        )
    )
    passed = bool(
        degree4_gate
        and degree8_gate
        and coexistence_gates
        and fractionation_gate
        and lever_gate
        and finite_bounded
    )

    print(f"degree4_M_I={degree4_isotropic:.10f}")
    print(f"degree4_M_N={degree4_nematic:.10f}")
    print(f"degree4_axisymmetric_error={degree4_error:.3e}")
    print(f"degree4_axisymmetric_benchmark={int(degree4_gate)}")
    print(f"coexistence_gates={int(coexistence_gates)}")
    print(f"mean_length_ratio={fractionation.mean_length_ratio:.8f}")
    print(
        "tail_enrichment_exponent="
        f"{fractionation.tail_enrichment_exponent:.8f}"
    )
    print(
        "first_enriched_length="
        f"{fractionation.first_enriched_length}"
    )
    print(f"length_fractionation={int(fractionation_gate)}")
    print(f"lever_rule={int(lever_gate)}")
    if degree8 is None:
        print("degree8_modal_check=skipped_in_quick_mode")
    else:
        degree8_result = degree8.result
        print(
            "degree8_M_I="
            f"{degree8_result.isotropic.state.target_molecular_density:.10f}"
        )
        print(
            "degree8_M_N="
            f"{degree8_result.nematic.result.state.target_molecular_density:.10f}"
        )
        print(f"degree8_axisymmetric_error={degree8_error:.3e}")
        print(f"degree4_to_degree8_drift={modal_drift:.8f}")
    print(f"modal_cutoff_reported={0 if arguments.quick else 1}")
    for diameter, scan in zip(diameters, finite_scans):
        signs = ",".join(
            f"{point.residual.pressure_residual:+.8f}"
            for point in scan.points
            if point.residual is not None
        )
        print(
            f"finite_D={diameter:.2f} status={scan.status} "
            f"pressure_residuals={signs}"
        )
    print(f"finite_geometry_bounded_status={int(finite_bounded)}")
    print("finite_geometry_root_claimed=0")
    if passed:
        if arguments.quick:
            print(
                "check=passed: quick full-sphere WLC coexistence gates pass; "
                "degree-8 modal reproduction was skipped"
            )
        else:
            print(
                "check=passed: full-sphere WLC coexistence is exact in aggregate "
                "length and bounded by modal and branch gates"
            )
        return 0
    print("check=failed: one or more coexistence gates did not close")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
