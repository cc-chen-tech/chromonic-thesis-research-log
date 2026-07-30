from dataclasses import replace

import numpy as np
import pytest

from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from scripts import check_chapter6_terminal_theorem as theorem_checker
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
    evaluate_chapter6_onsager_terminal_spectrum,
    evaluate_chapter6_terminal_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_terminal_curvature,
)
from chromonic.odf import onsager_legendre_eigenvalue


@pytest.fixture(scope="module")
def degree_four_terminal():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[0]
    _, source, _ = raw_checker._solve_authoritative_source(config)
    return evaluate_chapter6_spherical_wlc_terminal_curvature(
        source,
        perturbation_size=2e-4,
    )


def test_closed_form_spectrum_matches_existing_onsager_normalization():
    for degree in range(2, 22, 2):
        assert chapter6_onsager_even_eigenvalue_closed_form(
            degree
        ) == pytest.approx(
            onsager_legendre_eigenvalue(degree),
            rel=1e-7,
            abs=1e-11,
        )


def test_terminal_spectrum_satisfies_exact_recurrence():
    result = evaluate_chapter6_onsager_terminal_spectrum(20)

    assert np.array_equal(result.degrees, np.arange(2, 22, 2))
    assert np.isnan(result.recurrence_ratios[0])
    for index, degree in enumerate(result.degrees[1:], start=1):
        n = int(degree) // 2
        expected = ((2 * n - 3) * (2 * n - 1)) / (4 * n * (n + 1))
        assert result.recurrence_ratios[index] == (
            result.eigenvalues[index] / result.eigenvalues[index - 1]
        )
        assert result.recurrence_ratios[index] == pytest.approx(
            expected,
            rel=0.0,
            abs=2e-14,
        )
    assert result.status == "chapter6_onsager_terminal_spectrum_evaluated"
    assert not result.degrees.flags.writeable
    assert not result.eigenvalues.flags.writeable
    assert not result.scaled_eigenvalues.flags.writeable


def test_scaled_terminal_spectrum_converges_monotonically_to_one():
    result = evaluate_chapter6_onsager_terminal_spectrum(
        maximum_degree=400,
        minimum_degree=20,
    )

    assert np.all(result.eigenvalues < 0.0)
    assert np.all(np.diff(result.scaled_eigenvalues) > 0.0)
    assert np.all(result.scaled_eigenvalues < 1.0)
    assert result.scaled_eigenvalues[-1] > 0.996
    assert result.maximum_asymptotic_error < 0.005


@pytest.mark.parametrize("degree", [True, 2.0, "2"])
def test_closed_form_spectrum_rejects_noninteger_degrees(degree):
    with pytest.raises(TypeError, match="integer"):
        chapter6_onsager_even_eigenvalue_closed_form(degree)


@pytest.mark.parametrize("degree", [-2, 0, 1, 3, 5])
def test_closed_form_spectrum_rejects_nonpositive_or_odd_degrees(degree):
    with pytest.raises(ValueError, match="positive and even"):
        chapter6_onsager_even_eigenvalue_closed_form(degree)


@pytest.mark.parametrize(
    ("maximum_degree", "minimum_degree"),
    [
        (True, 2),
        (4.0, 2),
        (0, 2),
        (3, 2),
        (4, 0),
        (4, 3),
        (2, 4),
    ],
)
def test_terminal_spectrum_rejects_invalid_intervals(
    maximum_degree,
    minimum_degree,
):
    error = TypeError if isinstance(maximum_degree, (bool, float)) else ValueError
    with pytest.raises(error):
        evaluate_chapter6_onsager_terminal_spectrum(
            maximum_degree=maximum_degree,
            minimum_degree=minimum_degree,
        )


def test_terminal_factorization_matches_authoritative_residual(
    degree_four_terminal,
):
    result = evaluate_chapter6_terminal_factorization(degree_four_terminal)

    assert np.allclose(
        result.predicted_residual_responses,
        degree_four_terminal.residual_responses,
        rtol=0.0,
        atol=2e-8,
    )
    assert np.allclose(
        result.predicted_raw_curvatures,
        degree_four_terminal.raw_curvatures,
        rtol=0.0,
        atol=2e-8,
    )
    assert np.allclose(
        result.predicted_density_ratios,
        degree_four_terminal.density_ratios,
        rtol=0.0,
        atol=2e-8,
    )
    assert result.maximum_degree == 4
    assert result.onsager_eigenvalue == pytest.approx(-np.pi / 256.0)
    assert result.maximum_factorization_error < 2e-8
    assert result.closed
    assert result.status == "chapter6_terminal_factorization_closed"
    assert not result.predicted_residual_responses.flags.writeable
    assert not result.predicted_raw_curvatures.flags.writeable


def test_terminal_factorization_fails_closed_on_inconsistent_observation(
    degree_four_terminal,
):
    inconsistent = replace(
        degree_four_terminal,
        residual_responses=degree_four_terminal.residual_responses + 0.01,
    )

    result = evaluate_chapter6_terminal_factorization(inconsistent)

    assert result.maximum_factorization_error >= 0.01 - 1e-12
    assert not result.closed
    assert result.status == "chapter6_terminal_factorization_not_closed"


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.nan, np.inf])
def test_terminal_factorization_rejects_invalid_tolerance(
    degree_four_terminal,
    tolerance,
):
    with pytest.raises(ValueError, match="tolerance"):
        evaluate_chapter6_terminal_factorization(
            degree_four_terminal,
            factorization_tolerance=tolerance,
        )


def test_terminal_factorization_rejects_invalid_terminal_inputs(
    degree_four_terminal,
):
    with pytest.raises(TypeError, match="terminal"):
        evaluate_chapter6_terminal_factorization(object())

    with pytest.raises(ValueError, match="greater than two"):
        evaluate_chapter6_terminal_factorization(
            replace(degree_four_terminal, maximum_degree=2)
        )

    bad_density_state = replace(
        degree_four_terminal.source.state,
        target_molecular_density=np.nan,
    )
    bad_density_source = replace(
        degree_four_terminal.source,
        state=bad_density_state,
    )
    with pytest.raises(ValueError, match="density"):
        evaluate_chapter6_terminal_factorization(
            replace(degree_four_terminal, source=bad_density_source)
        )

    bad_geometry = replace(
        degree_four_terminal.source.state.geometry,
        angular_excluded_scale=np.nan,
    )
    bad_geometry_state = replace(
        degree_four_terminal.source.state,
        geometry=bad_geometry,
    )
    bad_geometry_source = replace(
        degree_four_terminal.source,
        state=bad_geometry_state,
    )
    with pytest.raises(ValueError, match="excluded scale"):
        evaluate_chapter6_terminal_factorization(
            replace(degree_four_terminal, source=bad_geometry_source)
        )


def _closed_checker_row(config, **changes):
    degree = int(config.maximum_degree)
    row = theorem_checker.Chapter6TerminalTheoremRow(
        maximum_degree=degree,
        molecular_density=2.75,
        onsager_eigenvalue=-degree**-3,
        segment_response=-2.0 / degree**2,
        residual_response=0.999999,
        raw_curvature=5.5 / degree**2,
        density_ratio=1.0 - degree**-5,
        factorization_error=1e-12,
        factorization_closed=True,
        terminal_signs_valid=True,
        phase_closed=True,
        status="closed",
    )
    return replace(row, **changes)


def _closed_spectrum_gate(**changes):
    gate = theorem_checker.Chapter6TerminalSpectrumGate(
        maximum_degree=400,
        repository_match_error=8e-12,
        all_negative=True,
        scaled_initial=0.785,
        scaled_terminal=0.9966,
        asymptotic_contracts=True,
        maximum_asymptotic_error=0.004,
        status="closed",
    )
    return replace(gate, **changes)


def test_terminal_theorem_checker_binds_smoke_and_full_schedules(capsys):
    smoke_degrees = []

    def smoke_evaluator(config, initial_field):
        smoke_degrees.append(config.maximum_degree)
        return _closed_checker_row(config), np.zeros(config.maximum_degree // 2)

    assert theorem_checker.main(
        ["--mode", "smoke"],
        row_evaluator=smoke_evaluator,
        spectrum_evaluator=_closed_spectrum_gate,
    ) == 0
    assert smoke_degrees == [4]
    smoke_output = capsys.readouterr().out
    assert "high_degree_terminal_continuation=SKIPPED/NOT RUN" in smoke_output

    full_degrees = []

    def full_evaluator(config, initial_field):
        full_degrees.append(config.maximum_degree)
        return _closed_checker_row(config), np.zeros(config.maximum_degree // 2)

    assert theorem_checker.main(
        ["--mode", "full"],
        row_evaluator=full_evaluator,
        spectrum_evaluator=_closed_spectrum_gate,
    ) == 0
    assert full_degrees == [4, 8, 12, 16, 20]
    output = capsys.readouterr().out
    assert "check=passed: compact-response terminal theorem certified" in output
    assert "complete_continuum_coercivity=OPEN/NOT PROVED" in output


def test_production_spectrum_gate_accepts_exact_degree_two_four_plateau():
    gate = theorem_checker._evaluate_spectrum_gate()

    assert gate.repository_match_error < 1e-10
    assert gate.all_negative
    assert gate.asymptotic_contracts
    assert gate.status == "closed"


@pytest.mark.parametrize(
    ("changes", "failed_gate"),
    [
        ({"repository_match_error": 1e-4}, "spectrum_match"),
        ({"all_negative": False}, "onsager_sign"),
        ({"asymptotic_contracts": False}, "asymptotic_contraction"),
    ],
)
def test_terminal_theorem_checker_fails_closed_on_spectrum_gate(
    changes,
    failed_gate,
    capsys,
):
    assert theorem_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda config, initial: (
            _closed_checker_row(config),
            np.zeros(config.maximum_degree // 2),
        ),
        spectrum_evaluator=lambda: _closed_spectrum_gate(**changes),
    ) == 1
    assert f"first_failed_gate={failed_gate}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("changes", "failed_gate"),
    [
        ({"phase_closed": False}, "phase_closed"),
        ({"factorization_closed": False}, "factorization_closed"),
        ({"factorization_error": 1e-4}, "factorization_error"),
        ({"terminal_signs_valid": False}, "terminal_signs"),
        ({"segment_response": 0.01}, "terminal_signs"),
        ({"residual_response": -0.01}, "terminal_signs"),
        ({"raw_curvature": -0.01}, "terminal_signs"),
        ({"density_ratio": -0.01}, "terminal_signs"),
    ],
)
def test_terminal_theorem_checker_fails_closed_on_row_gate(
    changes,
    failed_gate,
    capsys,
):
    assert theorem_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda config, initial: (
            _closed_checker_row(config, **changes),
            np.zeros(config.maximum_degree // 2),
        ),
        spectrum_evaluator=_closed_spectrum_gate,
    ) == 1
    assert f"first_failed_gate={failed_gate}" in capsys.readouterr().out


def test_terminal_theorem_checker_requires_density_ratio_endpoint(capsys):
    assert theorem_checker.main(
        ["--mode", "full"],
        row_evaluator=lambda config, initial: (
            _closed_checker_row(config, density_ratio=0.5),
            np.zeros(config.maximum_degree // 2),
        ),
        spectrum_evaluator=_closed_spectrum_gate,
    ) == 1
    assert "first_failed_gate=density_ratio_endpoint" in capsys.readouterr().out


def test_terminal_theorem_checker_fails_closed_on_source_exception(capsys):
    def failing_evaluator(config, initial_field):
        raise ValueError("injected source failure")

    assert theorem_checker.main(
        ["--mode", "smoke"],
        row_evaluator=failing_evaluator,
        spectrum_evaluator=_closed_spectrum_gate,
    ) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=phase_source" in output
    assert "source_error=ValueError" in output
