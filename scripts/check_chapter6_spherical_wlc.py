"""Reproduce the finite-modal, exact-length full-sphere annealed WLC closure."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter6_spherical_annealed import (
    evaluate_chapter6_spherical_annealed_isotropic_state,
    evaluate_chapter6_spherical_annealed_population,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
    chapter6_spherical_onsager_actions,
)
from chromonic.chapter6_spherical_wlc import (
    chapter6_real_apolar_wlc_basis,
    chapter6_spherical_wlc_geometry,
    evaluate_chapter6_spherical_wlc_isotropic_state,
    evaluate_chapter6_spherical_wlc_population,
    evaluate_chapter6_spherical_wlc_propagator,
    solve_chapter6_spherical_wlc_phase,
)


def _basis_metrics() -> tuple[float, float, float]:
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    antipodal_error = float(
        np.max(
            np.abs(
                basis.basis_values[:, sphere.antipodal_indices]
                - basis.basis_values
            )
        )
    )
    gaunt_identity_error = float(
        np.max(
            np.abs(
                basis.gaunt_tensors[0]
                - np.eye(len(basis.mode_degrees))
            )
        )
    )
    return basis.gram_error, antipodal_error, gaunt_identity_error


def _axisymmetric_projection_error() -> float:
    sphere = chapter6_full_sphere_quadrature(20, 48)
    spherical_basis = chapter6_real_apolar_wlc_basis(4, sphere)
    axisymmetric_basis = even_legendre_wlc_basis(4, 48)
    axisymmetric_field = np.array([-0.8, 0.1])
    spherical_field = np.zeros(len(spherical_basis.mode_degrees) - 1)
    spherical_field[spherical_basis.axisymmetric_indices[1:] - 1] = (
        axisymmetric_field
    )
    lengths = np.array([1.0, 2.0, 5.0])
    spherical = evaluate_chapter6_spherical_wlc_propagator(
        spherical_basis,
        lengths,
        spherical_field,
        persistence_length=7.0,
    )
    axisymmetric = evaluate_chapter5_wlc_propagator(
        axisymmetric_basis,
        lengths,
        axisymmetric_field,
        persistence_length=7.0,
    )
    indices = spherical_basis.axisymmetric_indices
    return float(
        max(
            np.max(
                np.abs(
                    spherical.generator[np.ix_(indices, indices)]
                    - axisymmetric.generator
                )
            ),
            np.max(
                np.abs(
                    spherical.log_partition_factors
                    - axisymmetric.log_partition_factors
                )
            ),
            np.max(
                np.abs(
                    spherical.segment_harmonic_coefficients[:, indices]
                    - axisymmetric.segment_odf_coefficients
                )
            ),
        )
    )


def _exact_length_sum_error() -> float:
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    field = np.zeros(len(basis.mode_degrees) - 1)
    field[:5] = np.array([0.1, -0.05, -0.8, 0.04, -0.2])
    field[5:9] = np.array([0.01, -0.015, 0.02, -0.01])
    lengths = np.arange(1, 501, dtype=float)
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis,
        lengths,
        field,
        persistence_length=7.0,
    )
    density = 0.7
    multiplier = 2.0
    population = evaluate_chapter6_spherical_wlc_population(
        propagator,
        density,
        multiplier,
    )
    raw = np.exp(
        propagator.log_partition_factors - multiplier * lengths
    )
    amplitude = density / np.dot(lengths, raw)
    molecular_weights = amplitude * lengths * raw
    explicit_modes = np.einsum(
        "n,na->a",
        molecular_weights,
        propagator.segment_harmonic_coefficients,
        optimize=False,
    )
    return float(
        max(
            abs(population.amplitude - amplitude),
            abs(
                population.aggregate_density
                - amplitude * np.sum(raw)
            ),
            abs(
                population.second_length_moment
                - amplitude * np.dot(lengths**2, raw)
            ),
            np.max(
                np.abs(
                    population.molecular_harmonic_densities
                    - explicit_modes
                )
            ),
        )
    )


def _isotropic_metrics() -> tuple[float, float, float]:
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    geometry = chapter6_spherical_wlc_geometry(0.2)
    wlc = evaluate_chapter6_spherical_wlc_isotropic_state(
        basis=basis,
        molecular_density=0.6,
        beta=1.0,
        stacking_energy=0.4,
        geometry=geometry,
        persistence_length=7.0,
        maier_saupe_strength=0.3,
    )
    rigid = evaluate_chapter6_spherical_annealed_isotropic_state(
        quadrature=sphere,
        molecular_density=0.6,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.2,
        maier_saupe_strength=0.3,
        kernel_block_size=96,
    )
    population_error = max(
        abs(
            wlc.state.population.aggregate_density
            - rigid.population.aggregate_density
        ),
        abs(
            wlc.state.population.mean_length
            - rigid.population.mean_length
        ),
        abs(
            wlc.state.ideal_stacking_free_energy_density
            - rigid.stacking_free_energy_density
            - rigid.ideal_free_energy_density
        ),
    )
    analytic_angular_error = abs(
        wlc.state.angular_hard_free_energy_density
        - 0.2 * 0.6**2 * np.pi / 4.0
    )
    discrete_kernel_error = abs(rigid.angular_pair_average - np.pi / 4.0)
    return (
        float(population_error),
        float(analytic_angular_error),
        float(discrete_kernel_error),
    )


def _rotated_ordered_root(director=None):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    if director is None:
        director = np.array([0.3, -0.4, np.sqrt(0.75)])
    axis = np.asarray(director, dtype=float)
    axis /= np.linalg.norm(axis)
    projections = np.einsum(
        "ni,i->n",
        sphere.directions,
        axis,
        optimize=False,
    )
    shape = projections**2 - 1.0 / 3.0
    coefficients = np.einsum(
        "ax,x,x->a",
        basis.basis_values,
        shape,
        sphere.weights,
        optimize=True,
    )
    field = -12.0 * coefficients[1:]
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis,
        np.array([1.0]),
        field,
        persistence_length=10.0,
    )
    root = solve_chapter6_spherical_wlc_phase(
        basis=basis,
        molecular_density=0.5,
        initial_field_coefficients=field,
        initial_lambda_effective=propagator.dominant_eigenvalue + 1.0,
        beta=1.0,
        stacking_energy=0.4,
        geometry=chapter6_spherical_wlc_geometry(0.05),
        persistence_length=10.0,
        maier_saupe_strength=40.0,
        tolerance=1e-8,
        max_iterations=80,
        finite_difference_step=1e-5,
        require_ordered=True,
    )
    return root


def _rigid_limit_errors() -> np.ndarray:
    sphere = chapter6_full_sphere_quadrature(20, 48)
    x, y, _ = sphere.directions.T
    director = np.array([0.3, -0.4, np.sqrt(0.75)])
    projections = np.einsum(
        "ni,i->n",
        sphere.directions,
        director,
        optimize=False,
    )
    field_values = (
        -0.8 * (projections**2 - 1.0 / 3.0)
        + 0.12 * (x**4 - 6.0 * x**2 * y**2 + y**4)
    )
    density = 0.7
    multiplier = 1.5
    rigid = evaluate_chapter6_spherical_annealed_population(
        sphere,
        molecular_density=density,
        log_ratios=-multiplier - field_values,
    )
    errors = []
    for cutoff, persistence in ((2, 5.0), (4, 50.0), (6, 5000.0)):
        basis = chapter6_real_apolar_wlc_basis(cutoff, sphere)
        coefficients = np.einsum(
            "ax,x,x->a",
            basis.basis_values,
            field_values,
            sphere.weights,
            optimize=True,
        )
        propagator = evaluate_chapter6_spherical_wlc_propagator(
            basis,
            np.array([1.0]),
            coefficients[1:],
            persistence,
        )
        population = evaluate_chapter6_spherical_wlc_population(
            propagator,
            density,
            multiplier,
        )
        rigid_modes = np.einsum(
            "ax,x,x->a",
            basis.basis_values,
            rigid.molecular_orientation_density,
            sphere.weights,
            optimize=True,
        ) / density
        errors.append(
            max(
                abs(population.aggregate_density - rigid.aggregate_density),
                np.max(
                    np.abs(
                        population.segment_harmonic_coefficients[:6]
                        - rigid_modes[:6]
                    )
                ),
            )
        )
    return np.asarray(errors)


def _angular_cutoff_errors() -> np.ndarray:
    errors = []
    for polar_points, azimuth_points in ((12, 36), (20, 60), (28, 84)):
        sphere = chapter6_full_sphere_quadrature(
            polar_points,
            azimuth_points,
        )
        action = chapter6_spherical_onsager_actions(
            sphere,
            np.ones((1, len(sphere.weights))),
            block_size=96,
        )[0]
        errors.append(abs(np.dot(sphere.weights, action) - np.pi / 4.0))
    return np.asarray(errors)


def main() -> None:
    gram_error, antipodal_error, gaunt_error = _basis_metrics()
    axisymmetric_error = _axisymmetric_projection_error()
    infinite_sum_error = _exact_length_sum_error()
    isotropic_population_error, analytic_angular_error, rigid_cutoff_error = (
        _isotropic_metrics()
    )
    ordered = _rotated_ordered_root()
    axial_ordered = _rotated_ordered_root(np.array([0.0, 0.0, 1.0]))
    rigid_errors = _rigid_limit_errors()
    angular_errors = _angular_cutoff_errors()
    ordered_state = ordered.result.state
    nonaxisymmetric_l2 = (
        (ordered_state.basis.mode_degrees[1:] == 2)
        & (ordered_state.basis.mode_orders[1:] != 0)
    )
    nonaxisymmetric_norm = float(
        np.linalg.norm(
            ordered_state.field_coefficients[nonaxisymmetric_l2]
        )
    )
    rotated_scalars = np.array(
        [
            ordered_state.free_energy_density,
            ordered_state.virial_osmotic_pressure,
            ordered_state.second_rank_order_norm,
            ordered_state.population.tail_exponent,
        ]
    )
    axial_state = axial_ordered.result.state
    axial_scalars = np.array(
        [
            axial_state.free_energy_density,
            axial_state.virial_osmotic_pressure,
            axial_state.second_rank_order_norm,
            axial_state.population.tail_exponent,
        ]
    )
    rotation_scalar_error = float(np.max(np.abs(rotated_scalars - axial_scalars)))
    checks = {
        "basis_normalization": max(
            gram_error,
            antipodal_error,
            gaunt_error,
        )
        < 2e-12,
        "axisymmetric_projection": axisymmetric_error < 3e-12,
        "exact_infinite_length_sum": infinite_sum_error < 3e-12,
        "isotropic_spherocylinder_limit": (
            isotropic_population_error < 3e-12
            and analytic_angular_error < 3e-13
            and rigid_cutoff_error < 1e-4
        ),
        "ordered_stationarity": (
            ordered.stationary
            and ordered.result.max_abs_residual < 1e-8
            and ordered_state.second_rank_order_norm > 0.2
            and nonaxisymmetric_norm > 0.1
            and ordered_state.population.tail_exponent < 0.0
        ),
        "rotation_covariance": (
            axial_ordered.stationary and rotation_scalar_error < 1e-10
        ),
        "rigid_limit_trend": (
            np.all(np.diff(rigid_errors) < 0.0)
            and rigid_errors[-1] < 3e-4
        ),
        "angular_cutoff_reported": (
            np.all(np.diff(angular_errors) < 0.0)
            and angular_errors[-1] < 3e-5
        ),
        "pressure_identity": abs(ordered_state.pressure_identity_error) < 1e-8,
    }
    print(f"basis_gram_error={gram_error:.12e}")
    print(f"basis_antipodal_error={antipodal_error:.12e}")
    print(f"gaunt_identity_error={gaunt_error:.12e}")
    print(f"axisymmetric_projection_error={axisymmetric_error:.12e}")
    print(f"exact_length_sum_error={infinite_sum_error:.12e}")
    print(f"isotropic_population_error={isotropic_population_error:.12e}")
    print(f"isotropic_analytic_angular_error={analytic_angular_error:.12e}")
    print(f"rigid_discrete_kernel_error={rigid_cutoff_error:.12e}")
    print(f"ordered_residual={ordered.result.max_abs_residual:.12e}")
    print(f"ordered_S2={ordered_state.second_rank_order_norm:.12e}")
    print(f"ordered_nonaxisymmetric_field_norm={nonaxisymmetric_norm:.12e}")
    print(f"ordered_tail_exponent={ordered_state.population.tail_exponent:.12e}")
    print(f"rotation_scalar_error={rotation_scalar_error:.12e}")
    print(f"pressure_identity_error={ordered_state.pressure_identity_error:.12e}")
    print(
        "rigid_limit_errors="
        + ",".join(f"{error:.12e}" for error in rigid_errors)
    )
    print(
        "angular_cutoff_errors="
        + ",".join(f"{error:.12e}" for error in angular_errors)
    )
    for name, passed in checks.items():
        print(f"{name}={int(passed)}")
    if not all(checks.values()):
        failed = ", ".join(name for name, passed in checks.items() if not passed)
        raise SystemExit(f"check=failed: {failed}")
    print(
        "check=passed: homogeneous full-sphere annealed WLC closure is "
        "finite-modal and exact in aggregate length"
    )


if __name__ == "__main__":
    main()
