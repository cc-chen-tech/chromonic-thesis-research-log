import importlib.util
import numpy as np
from pathlib import Path
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_phase_residual,
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_bifurcation import (
    chapter5_wlc_infinite_susceptibility,
    chapter5_wlc_high_stiffness_spinodal,
    chapter5_wlc_long_chain_spinodal_limit,
    chapter5_wlc_rigid_spinodal,
    evaluate_chapter5_wlc_bifurcation,
    solve_chapter5_wlc_finite_spinodal,
    solve_chapter5_wlc_infinite_spinodal,
    wlc_single_chain_susceptibility,
)


_CHECKER_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts/check_chapter5_wlc_bifurcation.py"
)
_CHECKER_SPEC = importlib.util.spec_from_file_location(
    "chapter5_wlc_bifurcation_checker", _CHECKER_PATH
)
assert _CHECKER_SPEC is not None and _CHECKER_SPEC.loader is not None
_CHECKER_MODULE = importlib.util.module_from_spec(_CHECKER_SPEC)
_CHECKER_SPEC.loader.exec_module(_CHECKER_MODULE)
_bifurcation_gate_has_failure = _CHECKER_MODULE._bifurcation_gate_has_failure


def test_single_chain_susceptibility_has_controlled_limits():
    lengths = np.array([1.0, 3.0, 10.0])
    rigid = wlc_single_chain_susceptibility(
        lengths=lengths,
        angular_degree=2,
        persistence_length=1e10,
    )
    flexible = wlc_single_chain_susceptibility(
        lengths=np.array([10.0, 100.0, 1000.0]),
        angular_degree=2,
        persistence_length=3.0,
    )

    assert np.allclose(rigid, lengths, rtol=2e-9)
    assert flexible[-1] == pytest.approx(2.0, rel=2e-3)
    assert np.all(np.diff(flexible) > 0.0)


def test_single_chain_susceptibility_matches_partition_second_derivative():
    basis = even_legendre_wlc_basis(8, 128)
    lengths = np.array([1.0, 3.0, 7.0])
    step = 2e-4
    plus = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.array([step, 0.0, 0.0, 0.0]),
        persistence_length=5.0,
    )
    zero = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.zeros(4),
        persistence_length=5.0,
    )
    minus = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.array([-step, 0.0, 0.0, 0.0]),
        persistence_length=5.0,
    )
    second_derivative = (
        plus.log_partition_factors
        - 2.0 * zero.log_partition_factors
        + minus.log_partition_factors
    ) / step**2
    expected = lengths * wlc_single_chain_susceptibility(
        lengths=lengths,
        angular_degree=2,
        persistence_length=5.0,
    )

    assert np.allclose(
        second_derivative,
        expected,
        rtol=2e-5,
        atol=2e-8,
    )


@pytest.mark.parametrize(
    ("lengths", "degree", "persistence_length"),
    [
        (np.array([]), 2, 1.0),
        (np.array([1.0, 0.0]), 2, 1.0),
        (np.array([1.0]), 3, 1.0),
        (np.array([1.0]), 0, 1.0),
        (np.array([1.0]), 2, 0.0),
    ],
)
def test_single_chain_susceptibility_rejects_invalid_inputs(
    lengths,
    degree,
    persistence_length,
):
    with pytest.raises(ValueError):
        wlc_single_chain_susceptibility(
            lengths=lengths,
            angular_degree=degree,
            persistence_length=persistence_length,
        )


def test_finite_bifurcation_gain_matches_full_residual_jacobian():
    basis = even_legendre_wlc_basis(8, 128)
    state = evaluate_chapter5_wlc_bifurcation(
        molecular_density=2.0,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_degrees=tuple(int(value) for value in basis.degrees[1:]),
    )
    step = 1e-6
    columns = []
    mass_derivatives = []
    for index in range(4):
        plus_field = np.zeros(4)
        minus_field = np.zeros(4)
        plus_field[index] = step
        minus_field[index] = -step
        plus = evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=np.arange(1, 81, dtype=float),
            molecular_density=2.0,
            field_coefficients=plus_field,
            lambda_effective=state.lambda_effective,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )
        minus = evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=np.arange(1, 81, dtype=float),
            molecular_density=2.0,
            field_coefficients=minus_field,
            lambda_effective=state.lambda_effective,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )
        columns.append(
            (plus.field_residuals - minus.field_residuals) / (2.0 * step)
        )
        mass_derivatives.append(
            (plus.relative_mass_residual - minus.relative_mass_residual)
            / (2.0 * step)
        )
    jacobian = np.column_stack(columns)

    assert np.allclose(
        jacobian,
        np.diag(state.modal_residual_eigenvalues),
        atol=2e-8,
    )
    assert np.max(np.abs(mass_derivatives)) < 2e-8
    assert state.molecular_density_residual == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("persistence_length", [3.0, 10.0, 100.0])
def test_p2_is_the_leading_finite_wlc_mode(persistence_length):
    state = evaluate_chapter5_wlc_bifurcation(
        molecular_density=2.0,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=persistence_length,
        angular_degrees=(2, 4, 6, 8),
    )

    assert state.leading_degree == 2
    assert state.modal_gains[0] == pytest.approx(max(state.modal_gains))
    assert np.allclose(
        state.modal_residual_eigenvalues,
        1.0 - state.modal_gains,
    )
    assert state.geometric_ratio > 0.0
    assert state.mean_length > 1.0


@pytest.mark.parametrize(
    ("geometric_ratio", "persistence_length"),
    [(0.2, 3.0), (0.72, 8.0), (0.93, 30.0)],
)
def test_infinite_susceptibility_matches_direct_geometric_sum(
    geometric_ratio,
    persistence_length,
):
    lengths = np.arange(1, 4000, dtype=float)
    molecular_weights = lengths * geometric_ratio**lengths
    direct = np.dot(
        molecular_weights,
        wlc_single_chain_susceptibility(
            lengths=lengths,
            angular_degree=2,
            persistence_length=persistence_length,
        ),
    ) / np.sum(molecular_weights)
    analytic = chapter5_wlc_infinite_susceptibility(
        geometric_ratio=geometric_ratio,
        angular_degree=2,
        persistence_length=persistence_length,
    )

    assert analytic == pytest.approx(direct, rel=2e-12)


@pytest.mark.parametrize("persistence_length", [3.0, 10.0, 100.0])
def test_finite_spinodal_converges_to_infinite_support(persistence_length):
    infinite = solve_chapter5_wlc_infinite_spinodal(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=persistence_length,
    )
    finite = solve_chapter5_wlc_finite_spinodal(
        length_cutoff=240,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=persistence_length,
    )

    assert finite.molecular_density == pytest.approx(
        infinite.molecular_density,
        rel=2e-9,
    )
    assert infinite.p2_gain == pytest.approx(1.0, abs=2e-12)
    assert abs(infinite.spinodal_residual) < 2e-12


def test_rigid_spinodal_satisfies_closed_moment_equation():
    rigid = chapter5_wlc_rigid_spinodal(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    lhs = (
        np.pi
        * rigid.molecular_density
        * np.sqrt(1.0 + 4.0 * rigid.molecular_density)
        / 16.0
    )

    assert lhs == pytest.approx(1.0, abs=2e-12)
    assert rigid.effective_susceptibility == pytest.approx(
        2.0 * rigid.mean_length - 1.0
    )


def test_high_stiffness_formula_has_second_order_remainder():
    errors = []
    for persistence_length in (2000.0, 4000.0):
        exact = solve_chapter5_wlc_infinite_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        asymptotic_density = chapter5_wlc_high_stiffness_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        errors.append(abs(exact.molecular_density - asymptotic_density))

    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.08)


def test_long_chain_flexible_limit_saturates_tangent_response():
    persistence_length = 7.0
    susceptibility = chapter5_wlc_infinite_susceptibility(
        geometric_ratio=1.0 - 1e-10,
        angular_degree=2,
        persistence_length=persistence_length,
    )
    limiting_density = chapter5_wlc_long_chain_spinodal_limit(
        excluded_volume_scale=1.0,
        persistence_length=persistence_length,
    )

    assert susceptibility == pytest.approx(
        2.0 * persistence_length / 3.0,
        rel=2e-8,
    )
    assert limiting_density == pytest.approx(
        24.0 / (np.pi * persistence_length)
    )


def _closed_bifurcation_gate_controls():
    return dict(
        leading_degrees=(2, 2, 2),
        spinodal_residuals=(1.0e-14, -2.0e-14, 0.0),
        final_cutoff_errors=(2.0e-15, -3.0e-15, 4.0e-15),
        rigid_equation_error=1.0e-14,
        diagonal_error=1.0e-12,
        off_diagonal_error=1.0e-12,
        mass_derivative=1.0e-11,
        scaled_remainders=(1.9570, 1.9579, 1.9584),
    )


def test_bifurcation_checker_gate_accepts_complete_closed_evidence():
    assert not _bifurcation_gate_has_failure(
        **_closed_bifurcation_gate_controls()
    )


@pytest.mark.parametrize(
    ("control", "bad_value"),
    [
        ("leading_degrees", (2, 4, 2)),
        ("spinodal_residuals", (0.0, 3.0e-10, 0.0)),
        ("final_cutoff_errors", (0.0, 2.0e-9, 0.0)),
        ("rigid_equation_error", 3.0e-10),
    ],
)
def test_bifurcation_checker_gate_rejects_missing_threshold_evidence(
    control,
    bad_value,
):
    controls = _closed_bifurcation_gate_controls()
    controls[control] = bad_value

    assert _bifurcation_gate_has_failure(**controls)
