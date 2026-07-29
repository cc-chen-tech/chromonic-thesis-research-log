from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("flint")

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_arb_coexistence import (
    assemble_chapter5_wlc_arb_branch_atlas,
    certify_chapter5_wlc_arb_branch_tube,
    certify_chapter5_wlc_arb_local_root,
    evaluate_chapter5_wlc_arb_coexistence_box,
)
from chromonic.chapter5_wlc_branch_certificates import (
    evaluate_chapter5_wlc_full_coexistence_vector,
)


def _finite_difference_jacobian(function, center, step=1e-6):
    columns = []
    for index in range(center.size):
        delta = step * max(1.0, abs(center[index]))
        left = center.copy()
        right = center.copy()
        left[index] -= delta
        right[index] += delta
        columns.append((function(right) - function(left)) / (2.0 * delta))
    return np.column_stack(columns)


@pytest.mark.parametrize("maximum_degree", (4, 8))
def test_exact_arb_gaunt_and_onsager_agree_with_binary64_basis(maximum_degree):
    center = np.array(
        [1.97, 2.36]
        + [-0.66, -0.05, -0.007, -0.001][: maximum_degree // 2]
        + [1.316],
        dtype=float,
    )
    result = evaluate_chapter5_wlc_arb_coexistence_box(
        center=center,
        radii=np.full(center.size, 1e-12),
        maximum_degree=maximum_degree,
        persistence_length=10.0,
        precision_bits=128,
    )
    basis = even_legendre_wlc_basis(maximum_degree, 96)

    assert result.exact_gaunt_enclosed
    assert result.exact_onsager_enclosed
    # The production binary64 basis is assembled by Gauss quadrature and has
    # roundoff-sized nonzero entries where the exact Gaunt coefficient is zero.
    # Arb encloses the exact analytic coefficients, so agreement—not literal
    # containment of quadrature noise—is the correct cross-check.
    assert np.max(
        np.maximum(
            result.gaunt_lower - basis.gaunt_tensors,
            basis.gaunt_tensors - result.gaunt_upper,
        )
    ) < 2e-12
    assert np.max(
        np.maximum(
            result.onsager_lower - basis.onsager_eigenvalues,
            basis.onsager_eigenvalues - result.onsager_upper,
        )
    ) < 2e-15


def test_arb_full_residual_and_jacobian_enclose_binary64_values():
    maximum_degree = 4
    center = np.array([1.97, 2.36, -0.66, -0.05, 1.316], dtype=float)
    radii = np.full(center.size, 2e-7)
    result = evaluate_chapter5_wlc_arb_coexistence_box(
        center=center,
        radii=radii,
        maximum_degree=maximum_degree,
        persistence_length=10.0,
        precision_bits=128,
    )
    basis = even_legendre_wlc_basis(maximum_degree, 96)

    def residual(vector):
        return evaluate_chapter5_wlc_full_coexistence_vector(
            basis=basis,
            variable_vector=vector,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        ).residual_vector

    center_residual = residual(center)
    jacobian = _finite_difference_jacobian(residual, center)
    log_step = 1e-6
    log_persistence_derivative = (
        evaluate_chapter5_wlc_full_coexistence_vector(
            basis=basis,
            variable_vector=center,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0 * np.exp(log_step),
        ).residual_vector
        - evaluate_chapter5_wlc_full_coexistence_vector(
            basis=basis,
            variable_vector=center,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0 * np.exp(-log_step),
        ).residual_vector
    ) / (2.0 * log_step)

    assert result.residual_interval_certified
    assert result.jacobian_interval_certified
    assert np.all(result.residual_lower <= center_residual)
    assert np.all(result.residual_upper >= center_residual)
    assert np.all(result.jacobian_lower <= jacobian + 2e-7)
    assert np.all(result.jacobian_upper >= jacobian - 2e-7)
    assert np.all(
        result.log_persistence_derivative_lower
        <= log_persistence_derivative + 2e-7
    )
    assert np.all(
        result.log_persistence_derivative_upper
        >= log_persistence_derivative - 2e-7
    )
    assert result.isotropic_tail_gap_lower > 0.0
    assert result.nematic_tail_gap_lower > 0.0


def test_arb_coexistence_box_rejects_tail_pole():
    center = np.array([1.97, 2.36, -0.66, -0.05, 0.0], dtype=float)
    with pytest.raises(RuntimeError, match="normalizable"):
        evaluate_chapter5_wlc_arb_coexistence_box(
            center=center,
            radii=np.full(center.size, 1e-6),
            maximum_degree=4,
            persistence_length=10.0,
            precision_bits=128,
        )


def test_arb_krawczyk_certifies_the_l10_p20_binodal_root_unique():
    center = np.array(
        [
            1.9715789006159528,
            2.3655134575319896,
            -0.6637579295445922,
            -0.05288006094323031,
            -0.007450535404823409,
            -0.00115576851520927,
            -0.0001783751591893984,
            -2.6542134235240752e-05,
            -3.7817772448405646e-06,
            -5.177732112989061e-07,
            -6.862313706822265e-08,
            -8.866819505954499e-09,
            1.3167241623616368,
        ],
        dtype=float,
    )
    certificate = certify_chapter5_wlc_arb_local_root(
        center=center,
        radii=np.full(center.size, 1e-6),
        maximum_degree=20,
        persistence_length=10.0,
        precision_bits=160,
    )

    assert certificate.certified_unique
    assert certificate.krawczyk.center_residual_enclosed
    assert certificate.krawczyk.krawczyk_strictly_inside
    assert certificate.root_box_enclosure.tails_normalizable
    assert certificate.root_box_enclosure.nematic_tail_gap_lower > 0.36
    relative_image_radius = max(
        max(abs(float(lower)), abs(float(upper))) / radius
        for lower, upper, radius in zip(
            certificate.krawczyk.krawczyk_lower,
            certificate.krawczyk.krawczyk_upper,
            certificate.root_box_enclosure.radii,
        )
    )
    assert relative_image_radius < 0.13
    assert (
        certificate.status
        == "chapter5_wlc_finite_modal_unique_root_certified"
    )


def test_arb_tangent_tube_certifies_a_nonzero_l10_branch_interval():
    center = np.array(
        [
            1.9715789006159528,
            2.3655134575319896,
            -0.6637579295445922,
            -0.05288006094323031,
            -0.007450535404823409,
            -0.00115576851520927,
            -0.0001783751591893984,
            -2.6542134235240752e-05,
            -3.7817772448405646e-06,
            -5.177732112989061e-07,
            -6.862313706822265e-08,
            -8.866819505954499e-09,
            1.3167241623616368,
        ],
        dtype=float,
    )
    tangent = np.array(
        [
            -0.5567425010678015,
            -0.3769241168528435,
            -0.06069722838967804,
            -0.027052274169955887,
            -0.007748930761508248,
            -0.0019023896913786481,
            -0.0004120069099709286,
            -7.99467513396703e-05,
            -1.4123766556269414e-05,
            -2.311003255582843e-06,
            -3.5606882157814265e-07,
            -5.236283224396608e-08,
            0.37718627088032053,
        ],
        dtype=float,
    )
    certificate = certify_chapter5_wlc_arb_branch_tube(
        center=center,
        log_persistence_tangent=tangent,
        remainder_radii=np.full(center.size, 1e-6),
        maximum_degree=20,
        persistence_length=10.0,
        log_persistence_half_width=1e-5,
        precision_bits=160,
    )

    assert certificate.certified_uniform_unique
    assert certificate.krawczyk.krawczyk_strictly_inside
    assert certificate.tube_enclosure.tails_normalizable
    assert certificate.log_persistence_half_width == 1e-5
    relative_image_radius = max(
        max(abs(float(lower)), abs(float(upper))) / radius
        for lower, upper, radius in zip(
            certificate.krawczyk.krawczyk_lower,
            certificate.krawczyk.krawczyk_upper,
            certificate.remainder_radii,
        )
    )
    assert relative_image_radius < 0.69
    wider = certify_chapter5_wlc_arb_branch_tube(
        center=center,
        log_persistence_tangent=tangent,
        remainder_radii=np.full(center.size, 1e-6),
        maximum_degree=20,
        persistence_length=10.0,
        log_persistence_half_width=3e-5,
        precision_bits=160,
    )
    assert not wider.certified_uniform_unique
    assert wider.status == "chapter5_wlc_finite_modal_branch_tube_open"

    open_atlas = assemble_chapter5_wlc_arb_branch_atlas(
        tubes=(certificate,),
        minimum_persistence_length=10.0,
        maximum_persistence_length=300.0,
    )
    assert open_atlas.all_tubes_certified
    assert not open_atlas.coverage_complete
    assert open_atlas.uncovered_log_intervals
    assert open_atlas.first_uncovered_persistence_interval == pytest.approx(
        (10.0 * np.exp(1e-5), 300.0)
    )
    assert open_atlas.status == "chapter5_wlc_arb_branch_atlas_has_gaps"

    second_center = 10.0 * np.exp(1.5e-5)
    second = replace(
        certificate,
        tube_enclosure=replace(
            certificate.tube_enclosure,
            persistence_length=second_center,
        ),
    )
    covered = assemble_chapter5_wlc_arb_branch_atlas(
        tubes=(certificate, second),
        minimum_persistence_length=10.0,
        maximum_persistence_length=10.0 * np.exp(2e-5),
    )
    assert covered.coverage_complete
    assert not covered.uncovered_log_intervals
    assert covered.status == "chapter5_wlc_arb_branch_atlas_covered"
