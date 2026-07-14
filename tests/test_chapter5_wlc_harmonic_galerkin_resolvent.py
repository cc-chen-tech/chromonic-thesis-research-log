from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_wlc_harmonic_galerkin_resolvent as harmonic_checker
from chromonic.chapter5_wlc_harmonic_galerkin_resolvent import (
    chapter5_wlc_harmonic_galerkin_evidence_status,
    chapter5_wlc_continuum_harmonic_resolvent,
    compare_chapter5_wlc_harmonic_galerkin_quadrature,
    evaluate_chapter5_wlc_harmonic_galerkin_path,
    evaluate_chapter5_wlc_harmonic_galerkin_resolvent,
    harmonic_galerkin_path_degree,
)


def _independent_theta_squared_matrix(maximum_degree, quadrature_points=512):
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(quadrature_points)
    nodes = 0.5 * (raw_nodes + 1.0)
    weights = 0.5 * raw_weights
    degrees = np.arange(0, maximum_degree + 1, 2)
    values = []
    for degree in degrees:
        coefficients = np.zeros(degree + 1)
        coefficients[degree] = 1.0
        values.append(
            np.sqrt(2.0 * degree + 1.0)
            * np.polynomial.legendre.legval(nodes, coefficients)
        )
    values = np.asarray(values)
    theta_squared = np.arccos(nodes) ** 2
    return np.einsum(
        "ix,jx,x,x->ij",
        values,
        values,
        theta_squared,
        weights,
        optimize=True,
    )


def test_continuum_harmonic_resolvent_is_exact_reference():
    result = chapter5_wlc_continuum_harmonic_resolvent()

    assert result.reduced_resolvent_constant == pytest.approx(
        np.pi**2 / 6.0,
        rel=0.0,
        abs=0.0,
    )
    assert result.evidence_label == "continuum_harmonic_theorem"
    assert result.status == "closed"


def test_harmonic_galerkin_matrix_matches_independent_projection():
    alpha = 12.0
    maximum_degree = 12
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        alpha,
        maximum_degree,
        quadrature_points=192,
    )
    theta_squared = _independent_theta_squared_matrix(maximum_degree)
    degrees = np.arange(0, maximum_degree + 1, 2)
    expected = np.diag(-0.5 * degrees * (degrees + 1.0))
    expected -= 0.5 * alpha**2 * theta_squared

    assert np.allclose(result.theta_squared_matrix, theta_squared, atol=2e-13)
    assert np.allclose(result.generator, expected, atol=3e-11)
    assert result.generator_symmetry_defect <= result.matrix_budget


def test_harmonic_galerkin_eigensystem_and_resolvent_close_directly():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        20.0,
        16,
        quadrature_points=224,
    )
    dominant = result.dominant_index
    projections = result.eigenvectors[0]
    gaps = result.eigenvalues[dominant] - result.eigenvalues[:dominant]
    direct = (
        result.top_two_spacing**2
        * np.sum(projections[:dominant] ** 2 / gaps**2)
        / projections[dominant] ** 2
    )
    flipped = projections * np.where(np.arange(len(projections)) % 2, -1, 1)
    direct_flipped = (
        result.top_two_spacing**2
        * np.sum(flipped[:dominant] ** 2 / gaps**2)
        / flipped[dominant] ** 2
    )

    assert result.dominant_index == result.source_state_count - 1
    assert result.top_two_spacing > 0.0
    assert result.dominant_projection_squared > 0.0
    assert result.source_parseval_defect <= result.identity_budget
    assert result.eigenvector_orthogonality_defect <= result.matrix_budget
    assert result.eigenpair_residual <= result.matrix_budget
    assert result.reduced_resolvent_constant == pytest.approx(direct, rel=2e-15)
    assert direct_flipped == pytest.approx(direct, rel=2e-15)
    assert result.harmonic_resolvent_ratio == pytest.approx(
        direct / (np.pi**2 / 6.0),
        rel=2e-15,
    )
    assert result.evidence_label == "finite_galerkin_certificate"
    assert result.status == "closed"


def test_harmonic_galerkin_result_is_frozen_and_arrays_are_read_only():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(8.0, 8, 96)

    with pytest.raises(FrozenInstanceError):
        result.top_two_spacing = 1.0
    for values in (
        result.theta_squared_matrix,
        result.generator,
        result.eigenvalues,
        result.eigenvectors,
    ):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0.0


@pytest.mark.parametrize(
    ("alpha", "maximum_degree", "quadrature_points", "match"),
    [
        (0.0, 8, 96, "localization_parameter"),
        (-1.0, 8, 96, "localization_parameter"),
        (np.inf, 8, 96, "localization_parameter"),
        (1.0, 0, 96, "maximum_degree"),
        (1.0, 3, 96, "maximum_degree"),
        (1.0, 8, 5, "quadrature_points"),
        (1.0, 8, True, "quadrature_points"),
    ],
)
def test_harmonic_galerkin_rejects_invalid_controls(
    alpha,
    maximum_degree,
    quadrature_points,
    match,
):
    with pytest.raises((TypeError, ValueError), match=match):
        evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
            alpha,
            maximum_degree,
            quadrature_points,
        )


def test_harmonic_galerkin_quadrature_refinement_closes_componentwise():
    comparison = compare_chapter5_wlc_harmonic_galerkin_quadrature(
        20.0,
        16,
        32,
        64,
        tolerance=1.0e-10,
    )

    assert comparison.matrix_difference <= comparison.tolerance
    assert comparison.spacing_difference <= comparison.tolerance
    assert comparison.projection_difference <= comparison.tolerance
    assert comparison.reduced_resolvent_difference <= comparison.tolerance
    assert comparison.status == "closed"


def test_harmonic_galerkin_quadrature_refinement_reports_unresolved_low_order():
    comparison = compare_chapter5_wlc_harmonic_galerkin_quadrature(
        320.0,
        36,
        20,
        40,
        tolerance=1.0e-8,
    )

    assert comparison.reduced_resolvent_difference > comparison.tolerance
    assert comparison.status == "unresolved"


def test_harmonic_galerkin_evidence_status_recomputes_derived_values():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(20.0, 16, 64)

    assert chapter5_wlc_harmonic_galerkin_evidence_status(result) == "closed"
    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(
            result,
            reduced_resolvent_constant=1.1 * result.reduced_resolvent_constant,
        )
    ) == "derived_identity_not_closed"
    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(result, top_two_spacing=np.nan)
    ) == "nonfinite"


def test_harmonic_galerkin_evidence_status_rejects_overflowing_returned_array():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(20.0, 16, 64)
    huge = np.full_like(result.generator, np.finfo(float).max / 4.0)

    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(result, generator=huge)
    ) == "returned_data_not_closed"


def test_harmonic_galerkin_evidence_status_does_not_scale_kappa_budget_with_generator():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(320.0, 108, 512)

    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(
            result,
            reduced_resolvent_constant=result.reduced_resolvent_constant + 0.01,
        )
    ) == "derived_identity_not_closed"


def test_harmonic_galerkin_evidence_status_requires_actual_residuals_below_budget():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(320.0, 108, 512)
    generator = np.array(result.generator, copy=True)
    generator[0, 0] += 0.005

    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(result, generator=generator)
    ) == "source_not_closed"


def test_harmonic_galerkin_evidence_status_recomputes_stored_budgets():
    result = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(20.0, 16, 64)

    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(result, matrix_budget=0.0, identity_budget=0.0)
    ) == "derived_identity_not_closed"


def test_harmonic_galerkin_evidence_status_reconstructs_quadrature_projection():
    low_order = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(10.0, 8, 6)

    assert chapter5_wlc_harmonic_galerkin_evidence_status(
        replace(low_order, quadrature_points=64)
    ) == "derived_identity_not_closed"


@pytest.mark.parametrize(
    ("alpha", "ratio", "expected"),
    [(10.0, 2.0, 8), (20.0, 3.0, 14), (320.0, 4.0, 72)],
)
def test_harmonic_galerkin_path_degree_rounds_up_to_even(alpha, ratio, expected):
    assert harmonic_galerkin_path_degree(alpha, ratio) == expected


def test_harmonic_galerkin_small_path_has_deterministic_labels_and_rows():
    result = evaluate_chapter5_wlc_harmonic_galerkin_path(
        localization_parameters=(10.0, 20.0),
        fixed_ratios=(2.0, 4.0),
        include_growing_path=True,
        quadrature_tolerance=1.0e-8,
    )

    assert len(result.rows) == 6
    assert [(row.path_label, row.localization_parameter) for row in result.rows] == [
        ("fixed_C=2", 10.0),
        ("fixed_C=2", 20.0),
        ("fixed_C=4", 10.0),
        ("fixed_C=4", 20.0),
        ("growing_C=sqrt(log(alpha))", 10.0),
        ("growing_C=sqrt(log(alpha))", 20.0),
    ]
    assert all(row.status == "closed" for row in result.rows)
    assert result.status == "path_evidence_closed"


def test_harmonic_galerkin_checker_smoke_is_truthful(capsys):
    status = harmonic_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_path_scan=SKIPPED/NOT RUN" in output
    assert "status=not_run" in output
    assert "check=passed: smoke validation only" in output


def _fake_checker_path(*, row_status="closed", evidence_label="path_evidence"):
    rows = []
    for ratio in (2.0, 3.0, 4.0, 6.0):
        for alpha in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0):
            degree = harmonic_galerkin_path_degree(alpha, ratio)
            finite_values = dict(
                localization_parameter=alpha,
                maximum_degree=degree,
                theta_squared_matrix=np.zeros((1, 1)),
                top_two_spacing=2.0 * alpha,
                dominant_projection_squared=2.0 / alpha,
                reduced_resolvent_constant=np.pi**2 / 6.0,
                harmonic_resolvent_ratio=1.0,
            )
            lower_order = max(64, 2 * (degree + 1))
            upper_order = 2 * lower_order
            lower = SimpleNamespace(**finite_values, quadrature_points=lower_order)
            upper = SimpleNamespace(**finite_values, quadrature_points=upper_order)
            rows.append(
                SimpleNamespace(
                    path_label=f"fixed_C={ratio:g}",
                    localization_parameter=alpha,
                    cutoff_ratio=ratio,
                    maximum_degree=degree,
                    comparison=SimpleNamespace(
                        localization_parameter=alpha,
                        maximum_degree=degree,
                        lower_quadrature_points=lower_order,
                        upper_quadrature_points=upper_order,
                        lower=lower,
                        upper=upper,
                        tolerance=1.0e-8,
                        matrix_difference=0.0,
                        spacing_difference=0.0,
                        projection_difference=0.0,
                        reduced_resolvent_difference=0.0,
                        status=row_status,
                    ),
                    status=row_status,
                )
            )
    for alpha in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0):
        ratio = np.sqrt(np.log(alpha))
        degree = harmonic_galerkin_path_degree(alpha, ratio)
        finite_values = dict(
            localization_parameter=alpha,
            maximum_degree=degree,
            theta_squared_matrix=np.zeros((1, 1)),
            top_two_spacing=2.0 * alpha,
            dominant_projection_squared=2.0 / alpha,
            reduced_resolvent_constant=np.pi**2 / 6.0,
            harmonic_resolvent_ratio=1.0,
        )
        lower_order = max(64, 2 * (degree + 1))
        upper_order = 2 * lower_order
        lower = SimpleNamespace(**finite_values, quadrature_points=lower_order)
        upper = SimpleNamespace(**finite_values, quadrature_points=upper_order)
        rows.append(
            SimpleNamespace(
                path_label="growing_C=sqrt(log(alpha))",
                localization_parameter=alpha,
                cutoff_ratio=ratio,
                maximum_degree=degree,
                comparison=SimpleNamespace(
                    localization_parameter=alpha,
                    maximum_degree=degree,
                    lower_quadrature_points=lower_order,
                    upper_quadrature_points=upper_order,
                    lower=lower,
                    upper=upper,
                    tolerance=1.0e-8,
                    matrix_difference=0.0,
                    spacing_difference=0.0,
                    projection_difference=0.0,
                    reduced_resolvent_difference=0.0,
                    status=row_status,
                ),
                status=row_status,
            )
        )
    return SimpleNamespace(
        rows=tuple(rows),
        evidence_label=evidence_label,
        nonlinear_wlc_status="nonlinear_wlc_comparison_open",
        status=(
            "path_evidence_closed"
            if row_status == "closed"
            else "path_evidence_unresolved"
        ),
    )


def test_harmonic_galerkin_full_checker_uses_authoritative_grid(capsys):
    seen = []

    def evaluator(**kwargs):
        seen.append(kwargs)
        return _fake_checker_path()

    status = harmonic_checker.main(
        ["--mode", "full"],
        path_evaluator=evaluator,
        evidence_status_evaluator=lambda result: "closed",
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert seen == [
        {
            "localization_parameters": (10.0, 20.0, 40.0, 80.0, 160.0, 320.0),
            "fixed_ratios": (2.0, 3.0, 4.0, 6.0),
            "include_growing_path": True,
            "quadrature_tolerance": 1.0e-8,
        }
    ]
    assert sum(
        " closed" in line
        and line.startswith(("fixed_C=", "growing_C="))
        for line in lines
    ) == 30
    assert lines[-1] == "check=passed: finite harmonic Galerkin path evidence closed"


@pytest.mark.parametrize(
    "path",
    [
        lambda: SimpleNamespace(
            **{
                **vars(_fake_checker_path()),
                "rows": _fake_checker_path().rows[:-1],
            }
        ),
        lambda: _fake_checker_path(row_status="unresolved"),
        lambda: _fake_checker_path(evidence_label="continuum_harmonic_theorem"),
        lambda: SimpleNamespace(
            **{
                **vars(_fake_checker_path()),
                "nonlinear_wlc_status": "nonlinear_wlc_comparison_closed",
            }
        ),
    ],
)
def test_harmonic_galerkin_full_checker_fails_closed_on_injected_path(capsys, path):
    status = harmonic_checker.main(
        ["--mode", "full"],
        path_evaluator=lambda **kwargs: path(),
        evidence_status_evaluator=lambda result: "closed",
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_closed"


def test_harmonic_galerkin_full_checker_rechecks_each_finite_certificate(capsys):
    calls = []

    def evidence_status(result):
        calls.append(result)
        return "source_not_closed" if len(calls) == 7 else "closed"

    status = harmonic_checker.main(
        ["--mode", "full"],
        path_evaluator=lambda **kwargs: _fake_checker_path(),
        evidence_status_evaluator=evidence_status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert len(calls) >= 7
    assert lines[-1] == "check=failed: status=not_closed"


def test_harmonic_galerkin_full_checker_binds_comparison_to_each_row(capsys):
    path = _fake_checker_path()
    reused = path.rows[0].comparison
    rows = tuple(
        SimpleNamespace(**{**vars(row), "comparison": reused})
        for row in path.rows
    )
    bad_path = SimpleNamespace(**{**vars(path), "rows": rows})

    status = harmonic_checker.main(
        ["--mode", "full"],
        path_evaluator=lambda **kwargs: bad_path,
        evidence_status_evaluator=lambda result: "closed",
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_closed"


def test_harmonic_galerkin_full_checker_locks_quadrature_schedule_and_tolerance(capsys):
    path = _fake_checker_path()
    first = path.rows[0]
    comparison = first.comparison
    lower = SimpleNamespace(**{**vars(comparison.lower), "quadrature_points": 6})
    upper = SimpleNamespace(**{**vars(comparison.upper), "quadrature_points": 7})
    bad_comparison = SimpleNamespace(
        **{
            **vars(comparison),
            "lower": lower,
            "upper": upper,
            "lower_quadrature_points": 6,
            "upper_quadrature_points": 7,
            "tolerance": 1.0e9,
        }
    )
    rows = (
        SimpleNamespace(**{**vars(first), "comparison": bad_comparison}),
        *path.rows[1:],
    )
    bad_path = SimpleNamespace(**{**vars(path), "rows": rows})

    status = harmonic_checker.main(
        ["--mode", "full"],
        path_evaluator=lambda **kwargs: bad_path,
        evidence_status_evaluator=lambda result: "closed",
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_closed"
