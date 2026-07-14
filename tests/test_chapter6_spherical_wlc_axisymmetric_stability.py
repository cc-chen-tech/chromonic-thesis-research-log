from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import (
    check_chapter6_spherical_wlc_axisymmetric_stability as stability_checker,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    classify_chapter6_spherical_wlc_competing_roots,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_reduced_hessian,
)


@pytest.fixture(scope="module")
def degree_four_competition():
    basis = chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )
    return classify_chapter6_spherical_wlc_competing_roots(
        basis=basis,
        molecular_density=2.26104370,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )


def _aligned_ordered_index(competition):
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        nonaxisymmetric_norm = np.linalg.norm(
            state.field_coefficients[orders != 0]
        )
        candidates.append((nonaxisymmetric_norm, index))
    return min(candidates)[1]


def test_reduced_hessian_certificate_matches_existing_competition(
    degree_four_competition,
):
    competition = degree_four_competition
    index = _aligned_ordered_index(competition)
    certificate = evaluate_chapter6_spherical_wlc_reduced_hessian(
        competition.roots[index].result,
        perturbation_size=2e-4,
    )

    assert np.allclose(
        certificate.reduced_hessian,
        competition.reduced_hessians[index],
        rtol=0.0,
        atol=2e-10,
    )
    assert np.allclose(
        certificate.eigenvalues,
        competition.reduced_hessian_eigenvalues[index],
        rtol=0.0,
        atol=2e-10,
    )
    assert certificate.symmetry_error == pytest.approx(
        competition.reduced_hessian_symmetry_errors[index],
        abs=2e-12,
    )
    assert certificate.status == "spherical_wlc_reduced_hessian_closed"


def test_reduced_hessian_certificate_rejects_nonstationary_source(
    degree_four_competition,
):
    index = _aligned_ordered_index(degree_four_competition)
    source = degree_four_competition.roots[index].result

    with pytest.raises(ValueError, match="stationary"):
        evaluate_chapter6_spherical_wlc_reduced_hessian(
            replace(source, max_abs_residual=1e-3),
        )


def test_axisymmetric_stability_separates_goldstone_and_physical_modes(
    degree_four_competition,
):
    competition = degree_four_competition
    index = _aligned_ordered_index(competition)
    result = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        competition.roots[index].result,
        perturbation_size=2e-4,
    )

    assert result.signed_orders == tuple(range(-4, 5))
    assert result.cross_block_max_abs < 5e-7
    assert result.paired_block_spectrum_error < 5e-7
    assert result.block_union_spectrum_error < 5e-7
    assert np.max(np.abs(result.goldstone_curvatures)) < 5e-6
    assert result.minimum_nongoldstone_curvature > 0.1
    assert result.locally_stable
    assert result.status == "spherical_wlc_axisymmetric_stability_closed"
    assert not result.goldstone_curvatures.flags.writeable
    assert all(not values.flags.writeable for values in result.block_eigenvalues)


def test_axisymmetric_stability_is_centered_step_stable(
    degree_four_competition,
):
    index = _aligned_ordered_index(degree_four_competition)
    source = degree_four_competition.roots[index].result
    coarse = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    fine = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=1e-4,
    )

    assert abs(
        coarse.minimum_nongoldstone_curvature
        - fine.minimum_nongoldstone_curvature
    ) < 2e-6
    assert np.max(
        np.abs(coarse.block_minimum_curvatures - fine.block_minimum_curvatures)
    ) < 2e-6


def test_axisymmetric_stability_rejects_isotropic_and_rotated_roots(
    degree_four_competition,
):
    competition = degree_four_competition
    order_norms = np.array(
        [root.result.state.second_rank_order_norm for root in competition.roots]
    )
    isotropic = competition.roots[int(np.argmin(order_norms))]
    aligned_index = _aligned_ordered_index(competition)
    rotated = next(
        root
        for index, root in enumerate(competition.roots)
        if root.stationary
        and index != aligned_index
        and root.result.state.second_rank_order_norm > 0.2
        and np.linalg.norm(
            root.result.state.field_coefficients[
                root.result.state.basis.mode_orders[1:] != 0
            ]
        )
        > 0.1
    )

    with pytest.raises(ValueError, match="ordered"):
        evaluate_chapter6_spherical_wlc_axisymmetric_stability(isotropic.result)
    with pytest.raises(ValueError, match="axisymmetric"):
        evaluate_chapter6_spherical_wlc_axisymmetric_stability(rotated.result)


def _fake_refinement_row(config):
    return SimpleNamespace(
        maximum_degree=config.maximum_degree,
        isotropic_density=config.reference_isotropic_density,
        nematic_density=config.reference_nematic_density,
        order_parameter=0.7,
        tail_enrichment_exponent=0.2,
        pressure_residual=1e-10,
        multiplier_residual=1e-12,
        full_sphere_residual=1e-11,
        cross_block_max_abs=2e-8,
        paired_block_spectrum_error=1e-9,
        block_union_spectrum_error=3e-9,
        goldstone_max_abs=2e-7,
        minimum_nongoldstone_curvature=0.2,
        step_difference=1e-7,
        signed_orders=tuple(range(-config.maximum_degree, config.maximum_degree + 1)),
        block_minimum_curvatures=np.full(
            2 * config.maximum_degree + 1,
            0.2,
        ),
        status="closed",
    )


def test_axisymmetric_stability_checker_binds_authoritative_refinement(capsys):
    calls = []

    def evaluator(config):
        calls.append(config)
        return _fake_refinement_row(config)

    status = stability_checker.main(
        ["--mode", "full"],
        row_evaluator=evaluator,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert tuple(
        (call.maximum_degree, call.polar_points, call.azimuth_points)
        for call in calls
    ) == ((4, 20, 48), (8, 24, 64), (12, 32, 96))
    assert sum(line.startswith("row ") for line in output.splitlines()) == 3
    assert "continuum_full_sphere_stability=OPEN/NOT PROVED" in output
    assert output.splitlines()[-1] == (
        "check=passed: finite-modal full-sphere WLC stability closed"
    )


def test_axisymmetric_stability_checker_smoke_is_truthful(capsys):
    calls = []

    def evaluator(config):
        calls.append(config)
        return _fake_refinement_row(config)

    status = stability_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert len(calls) == 1
    assert calls[0].maximum_degree == 4
    assert "authoritative_refinement=SKIPPED/NOT RUN" in output
    assert "continuum_full_sphere_stability=OPEN/NOT PROVED" not in output
    assert output.splitlines()[-1] == "check=passed: smoke validation only"
