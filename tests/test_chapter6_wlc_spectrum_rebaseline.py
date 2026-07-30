import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_spectrum_rebaseline as checker
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
)
from chromonic.odf import onsager_legendre_eigenvalue


def _independent_even_spectrum(degree: int) -> float:
    n = degree // 2
    log_magnitude = (
        math.log(math.pi)
        + math.lgamma(2 * n + 1)
        + math.lgamma(2 * n - 1)
        - (4 * n + 1) * math.log(2.0)
        - 2.0 * math.lgamma(n + 1)
        - math.lgamma(n)
        - math.lgamma(n + 2)
    )
    return -math.exp(log_magnitude)


def test_public_onsager_spectrum_matches_high_degree_closed_form() -> None:
    assert onsager_legendre_eigenvalue(0) == pytest.approx(math.pi / 4.0)
    for degree in (2, 4, 20, 40, 60, 80, 120, 400):
        observed = onsager_legendre_eigenvalue(degree)
        expected = _independent_even_spectrum(degree)
        assert observed < 0.0
        assert observed == pytest.approx(expected, rel=5e-13, abs=0.0)


def test_public_onsager_spectrum_obeys_exact_recurrence_to_degree_4000() -> None:
    previous = onsager_legendre_eigenvalue(2)
    for degree in range(4, 4002, 2):
        n = degree // 2
        current = onsager_legendre_eigenvalue(degree)
        expected_ratio = (
            (2 * n - 3) * (2 * n - 1) / (4.0 * n * (n + 1))
        )
        assert current < 0.0
        assert current / previous == pytest.approx(
            expected_ratio,
            rel=2e-11,
            abs=2e-14,
        )
        previous = current


def test_public_onsager_spectrum_keeps_odd_modes_zero() -> None:
    for degree in (1, 3, 19, 101, 3999):
        assert onsager_legendre_eigenvalue(degree) == 0.0


def test_chapter6_closed_form_delegates_to_public_spectrum() -> None:
    for degree in range(2, 402, 2):
        assert chapter6_onsager_even_eigenvalue_closed_form(
            degree
        ) == onsager_legendre_eigenvalue(degree)


def _synthetic_row() -> checker.Chapter6WLCSpectrumRebaselineRow:
    degree = 60
    density = 2.75
    second_moment = 21.0
    source = chapter6_axisymmetric_source_tail_bound(
        degree,
        density,
        checker.CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE,
    )
    threshold = 1.0 / (
        2.0
        * checker.CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE
        * second_moment
        * -onsager_legendre_eigenvalue(degree + 2)
    )
    shifted_cap = 0.1 * threshold
    return checker.Chapter6WLCSpectrumRebaselineRow(
        maximum_degree=degree,
        molecular_density=density,
        second_length_moment=second_moment,
        lambda_effective=0.5,
        root_max_abs_residual=1e-12,
        order_parameter=0.7,
        maximum_spectrum_relative_error=1e-14,
        maximum_recurrence_error=1e-14,
        lift_degrees=(80, 100, 120),
        lift_high_residuals=(3e-17, 4e-18, 1e-16),
        source_linf_tail_bound=source.field_linf_tail_bound,
        shifted_raw_maximum=density * shifted_cap,
        shifted_cap=shifted_cap,
        contraction_threshold=threshold,
        contraction_ratio=shifted_cap / threshold,
        high_degree_spectrum_negative=True,
        root_converged=True,
        ordered_branch=True,
        source_tail_closed=True,
        shifted_occupation_closed=True,
        lift_closed=True,
        low_projection_certified=False,
        reference_transfer_enclosed=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def test_rebaseline_checker_accepts_formula_consistent_row() -> None:
    row = _synthetic_row()

    assert checker._failed_gate(
        row,
        expected_maximum_degree=60,
        expected_contractive=True,
    ) is None


@pytest.mark.parametrize(
    ("replacement", "gate"),
    [
        ({"high_degree_spectrum_negative": False}, "spectrum_sign"),
        ({"maximum_spectrum_relative_error": 1e-5}, "spectrum_formula"),
        ({"maximum_recurrence_error": 1e-5}, "spectrum_recurrence"),
        ({"root_converged": False}, "root"),
        ({"root_max_abs_residual": 1e-3}, "root"),
        ({"order_parameter": 0.0}, "ordered_branch"),
        ({"lift_degrees": (80, 120)}, "lift_schedule"),
        ({"lift_high_residuals": (3e-17, 2e-6, 1e-16)}, "lift_residual"),
        ({"lift_high_residuals": (3e-17, 4e-18, 2e-10)}, "lift_residual"),
        ({"source_linf_tail_bound": 0.5}, "source_tail_identity"),
        ({"source_tail_closed": False}, "source_tail_identity"),
        ({"shifted_raw_maximum": 1.0}, "shifted_cap_identity"),
        ({"shifted_occupation_closed": False}, "shifted_cap_identity"),
        ({"contraction_threshold": 1.0}, "contraction_threshold"),
        ({"contraction_ratio": 2.0}, "contraction_identity"),
        ({"lift_closed": False}, "lift_residual"),
        ({"low_projection_certified": True}, "claim_boundary"),
        ({"reference_transfer_enclosed": True}, "claim_boundary"),
        ({"source_specific_p2_certified": True}, "claim_boundary"),
        ({"continuum_source_enclosed": True}, "claim_boundary"),
        ({"continuum_coercivity": True}, "claim_boundary"),
        ({"status": "not_closed"}, "status"),
    ],
)
def test_rebaseline_checker_rejects_injected_failures(
    replacement: dict[str, object],
    gate: str,
) -> None:
    from dataclasses import replace

    row = replace(_synthetic_row(), **replacement)

    assert checker._failed_gate(
        row,
        expected_maximum_degree=60,
        expected_contractive=True,
    ) == gate


def test_rebaseline_checker_rejects_wrong_crossing() -> None:
    row = _synthetic_row()

    assert checker._failed_gate(
        row,
        expected_maximum_degree=60,
        expected_contractive=False,
    ) == "refinement_crossing"


def test_rebaseline_checker_smoke_fails_closed_on_bad_row(capsys) -> None:
    from dataclasses import replace

    bad = replace(_synthetic_row(), maximum_spectrum_relative_error=1e-3)

    assert checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda _degree: bad,
    ) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=spectrum_formula" in output
    assert "check=failed" in output
