from dataclasses import replace

import numpy as np
import pytest

from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from scripts import check_chapter6_continuum_fredholm as fredholm_checker
from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_continuum_coercivity_certificate,
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)


@pytest.fixture(scope="module")
def degree_four_generalized():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[0]
    _, source, _ = raw_checker._solve_authoritative_source(config)
    raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    return evaluate_chapter6_spherical_wlc_generalized_stability(raw)


@pytest.fixture(scope="module")
def degree_four_factorization(degree_four_generalized):
    return evaluate_chapter6_fredholm_factorization(degree_four_generalized)


def test_fredholm_factorization_reconstructs_authoritative_hessian(
    degree_four_generalized,
):
    result = evaluate_chapter6_fredholm_factorization(
        degree_four_generalized
    )

    assert result.molecular_density == pytest.approx(2.2610436891)
    assert result.maximum_reconstruction_error < 2e-6
    assert result.operator_reconstruction_error < 2e-6
    assert np.max(result.goldstone_correction_residuals) < 2e-5
    assert np.allclose(
        result.compact_correction,
        result.compact_correction.T,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.min(result.correction_eigenvalues) == pytest.approx(
        -1.0,
        abs=2e-6,
    )
    assert result.finite_physical_ratio == pytest.approx(
        degree_four_generalized.minimum_physical_curvature
        / result.molecular_density
    )
    assert result.closed
    assert result.status == "chapter6_fredholm_factorization_closed"
    assert not result.susceptibility_half.flags.writeable
    assert not result.compact_correction.flags.writeable
    assert not result.predicted_whitened_hessian.flags.writeable


def test_fredholm_factorization_fails_closed_on_inconsistent_hessian(
    degree_four_generalized,
):
    dimension = len(degree_four_generalized.whitened_hessian)
    inconsistent = replace(
        degree_four_generalized,
        whitened_hessian=(
            degree_four_generalized.whitened_hessian
            + 0.01 * np.eye(dimension)
        ),
    )

    result = evaluate_chapter6_fredholm_factorization(inconsistent)

    assert result.maximum_reconstruction_error >= 0.009
    assert not result.closed
    assert result.status == "chapter6_fredholm_factorization_not_closed"


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.nan, np.inf])
def test_fredholm_factorization_rejects_invalid_tolerance(
    degree_four_generalized,
    tolerance,
):
    with pytest.raises(ValueError, match="tolerance"):
        evaluate_chapter6_fredholm_factorization(
            degree_four_generalized,
            factorization_tolerance=tolerance,
        )


def test_fredholm_factorization_rejects_invalid_sources(
    degree_four_generalized,
):
    with pytest.raises(TypeError, match="stability"):
        evaluate_chapter6_fredholm_factorization(object())

    bad_density_state = replace(
        degree_four_generalized.source.reduced_hessian.source.state,
        target_molecular_density=0.0,
    )
    bad_density_residual = replace(
        degree_four_generalized.source.reduced_hessian.source,
        state=bad_density_state,
    )
    bad_density_reduced = replace(
        degree_four_generalized.source.reduced_hessian,
        source=bad_density_residual,
    )
    bad_density_axisymmetric = replace(
        degree_four_generalized.source,
        reduced_hessian=bad_density_reduced,
    )
    with pytest.raises(ValueError, match="density"):
        evaluate_chapter6_fredholm_factorization(
            replace(
                degree_four_generalized,
                source=bad_density_axisymmetric,
            )
        )

    with pytest.raises(ValueError, match="dimensions"):
        evaluate_chapter6_fredholm_factorization(
            replace(
                degree_four_generalized,
                susceptibility_metric=(
                    degree_four_generalized.susceptibility_metric[:-1, :-1]
                ),
            )
        )

    bad_hessian = np.array(
        degree_four_generalized.whitened_hessian,
        copy=True,
    )
    bad_hessian[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_chapter6_fredholm_factorization(
            replace(
                degree_four_generalized,
                whitened_hessian=bad_hessian,
            )
        )


def test_continuum_coercivity_uses_supplied_minmax_error_bound(
    degree_four_factorization,
):
    margin = min(1.0, degree_four_factorization.finite_physical_ratio)
    tail = 0.2 * margin
    quotient = 0.05 * margin

    result = evaluate_chapter6_continuum_coercivity_certificate(
        degree_four_factorization,
        normalized_tail_bound=tail,
        normalized_quotient_bound=quotient,
    )

    assert result.total_normalized_error_bound == pytest.approx(0.25 * margin)
    assert result.finite_augmented_ratio == pytest.approx(margin)
    assert result.continuum_lower_ratio == pytest.approx(0.75 * margin)
    assert result.continuum_lower_curvature == pytest.approx(
        degree_four_factorization.molecular_density * 0.75 * margin
    )
    assert result.coercive
    assert result.status == "chapter6_continuum_coercivity_certified"


@pytest.mark.parametrize("factor", [1.0, 1.25])
def test_continuum_coercivity_fails_closed_at_or_above_margin(
    degree_four_factorization,
    factor,
):
    margin = min(1.0, degree_four_factorization.finite_physical_ratio)

    result = evaluate_chapter6_continuum_coercivity_certificate(
        degree_four_factorization,
        normalized_tail_bound=factor * margin,
    )

    assert result.continuum_lower_ratio <= 1e-15
    assert not result.coercive
    assert result.status == "chapter6_continuum_coercivity_not_certified"


@pytest.mark.parametrize("bound", [-1.0, np.nan, np.inf])
def test_continuum_coercivity_rejects_invalid_bounds(
    degree_four_factorization,
    bound,
):
    with pytest.raises(ValueError, match="bounds"):
        evaluate_chapter6_continuum_coercivity_certificate(
            degree_four_factorization,
            normalized_tail_bound=bound,
        )
    with pytest.raises(ValueError, match="bounds"):
        evaluate_chapter6_continuum_coercivity_certificate(
            degree_four_factorization,
            normalized_tail_bound=0.0,
            normalized_quotient_bound=bound,
        )


def test_continuum_coercivity_rejects_invalid_sources_and_boolean_bounds(
    degree_four_factorization,
):
    with pytest.raises(TypeError, match="factorization"):
        evaluate_chapter6_continuum_coercivity_certificate(object(), 0.1)
    with pytest.raises(TypeError, match="real scalars"):
        evaluate_chapter6_continuum_coercivity_certificate(
            degree_four_factorization,
            True,
        )
    with pytest.raises(ValueError, match="closed"):
        evaluate_chapter6_continuum_coercivity_certificate(
            replace(degree_four_factorization, closed=False),
            0.1,
        )


def _closed_checker_row(config, **changes):
    row = fredholm_checker.Chapter6ContinuumFredholmRow(
        maximum_degree=int(config.maximum_degree),
        molecular_density=2.75,
        minimum_physical_curvature=1.5,
        finite_physical_ratio=1.5 / 2.75,
        correction_minimum=-1.0,
        correction_maximum=-1e-4,
        maximum_reconstruction_error=1e-8,
        operator_reconstruction_error=2e-8,
        goldstone_correction_residual=3e-8,
        phase_closed=True,
        generalized_closed=True,
        factorization_closed=True,
        status="closed",
    )
    return replace(row, **changes)


def test_fredholm_checker_binds_smoke_and_full_schedules(capsys):
    smoke_degrees = []

    def smoke_evaluator(config, initial_field):
        smoke_degrees.append(config.maximum_degree)
        return _closed_checker_row(config), np.zeros(config.maximum_degree // 2)

    assert fredholm_checker.main(
        ["--mode", "smoke"],
        row_evaluator=smoke_evaluator,
    ) == 0
    assert smoke_degrees == [4]
    smoke_output = capsys.readouterr().out
    assert "complete_refinement=SKIPPED/NOT RUN" in smoke_output
    assert "continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED" in smoke_output

    full_degrees = []

    def full_evaluator(config, initial_field):
        full_degrees.append(config.maximum_degree)
        return _closed_checker_row(config), np.zeros(config.maximum_degree // 2)

    assert fredholm_checker.main(
        ["--mode", "full"],
        row_evaluator=full_evaluator,
    ) == 0
    assert full_degrees == [4, 8, 12]
    output = capsys.readouterr().out
    assert "continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED" in output
    assert "check=passed: continuum Fredholm reduction closed" in output


@pytest.mark.parametrize(
    ("changes", "failed_gate"),
    [
        ({"molecular_density": 0.0}, "row_domain"),
        ({"molecular_density": -2.75}, "row_domain"),
        ({"maximum_reconstruction_error": -1.0}, "row_domain"),
        ({"operator_reconstruction_error": -1.0}, "row_domain"),
        ({"goldstone_correction_residual": -1.0}, "row_domain"),
        (
            {"correction_minimum": -1.0, "correction_maximum": -2.0},
            "row_domain",
        ),
        (
            {"correction_minimum": 0.0, "correction_maximum": 0.0},
            "goldstone_spectrum",
        ),
        ({"finite_physical_ratio": 0.25}, "row_consistency"),
        ({"phase_closed": False}, "phase_closed"),
        ({"generalized_closed": False}, "generalized_closed"),
        ({"factorization_closed": False}, "factorization_closed"),
        ({"maximum_reconstruction_error": 1e-3}, "reconstruction_error"),
        ({"operator_reconstruction_error": 1e-3}, "reconstruction_error"),
        ({"goldstone_correction_residual": 1e-3}, "goldstone_correction"),
        ({"minimum_physical_curvature": -1e-3}, "finite_physical_curvature"),
        ({"finite_physical_ratio": -1e-3}, "finite_physical_curvature"),
    ],
)
def test_fredholm_checker_fails_closed_on_row_gate(
    changes,
    failed_gate,
    capsys,
):
    assert fredholm_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda config, initial: (
            _closed_checker_row(config, **changes),
            np.zeros(config.maximum_degree // 2),
        ),
    ) == 1
    assert f"first_failed_gate={failed_gate}" in capsys.readouterr().out


def test_fredholm_checker_fails_closed_on_source_exception(capsys):
    def failing_evaluator(config, initial_field):
        raise np.linalg.LinAlgError("injected source failure")

    assert fredholm_checker.main(
        ["--mode", "smoke"],
        row_evaluator=failing_evaluator,
    ) == 1
    output = capsys.readouterr().out
    assert "source_error=LinAlgError" in output
    assert "first_failed_gate=authoritative_source" in output
