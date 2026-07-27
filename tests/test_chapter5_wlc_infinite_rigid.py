from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import chromonic.chapter5_wlc_infinite_rigid as rigid_module
from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    Chapter5WLCContinuationFailure,
    Chapter5WLCInfiniteRigidScaledEndpoint,
    _prefactors_converged,
    _relative_change,
    continue_chapter5_wlc_infinite_rigid_refinement,
    evaluate_chapter5_wlc_infinite_rigid_effective_powers,
)


def _finite_rigid_seed():
    basis = even_legendre_wlc_basis(18, 192)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004] + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=192,
    )
    assert root.converged
    return root


def _fake_infinite_root(basis, persistence_length, converged=True):
    field = np.zeros(len(basis.degrees) - 1, dtype=float)
    state = SimpleNamespace(
        field_coefficients=field,
        mean_length=3.0 + 0.01 * persistence_length,
        spectral_population=SimpleNamespace(tail_exponent=-0.2),
        total_order_parameter=0.7,
    )
    phase = SimpleNamespace(state=state, lambda_effective=2.0)
    result = SimpleNamespace(
        isotropic_molecular_density=1.5,
        nematic_molecular_density=2.5,
        nematic=SimpleNamespace(result=phase),
        tails_normalizable=True,
    )
    return SimpleNamespace(
        result=result,
        converged=converged,
        status=("fake_converged" if converged else "fake_branch_lost"),
        transition_direction="isotropic_to_nematic",
    )


def test_infinite_rigid_modal_error_is_relative_below_one():
    assert _relative_change(0.1, 0.2) == pytest.approx(0.5)


def _scaled_endpoint_with_prefactor_errors(errors):
    observed = 1.0 + np.asarray(errors, dtype=float)
    return Chapter5WLCInfiniteRigidScaledEndpoint(
        persistence_length=1.0,
        maximum_degree=2,
        density_scaled=observed[0],
        mean_length_scaled=observed[1],
        tail_gap_scaled=observed[2],
        order_defect_scaled=observed[3],
        gap_mean_product=1.0,
        predicted_density_amplitude=1.0,
        predicted_mean_length_amplitude=1.0,
        predicted_tail_gap_amplitude=1.0,
        predicted_order_defect_amplitude=1.0,
    )


def test_infinite_rigid_prefactors_require_all_four_to_improve_below_ten_percent():
    left = _scaled_endpoint_with_prefactor_errors((0.2, 0.2, 0.2, 0.2))
    assert _prefactors_converged(
        left,
        _scaled_endpoint_with_prefactor_errors((0.05, 0.05, 0.05, 0.05)),
    )
    assert not _prefactors_converged(
        left,
        _scaled_endpoint_with_prefactor_errors((0.05, 0.05, 0.05, 0.11)),
    )
    assert not _prefactors_converged(
        _scaled_endpoint_with_prefactor_errors((0.04, 0.2, 0.2, 0.2)),
        _scaled_endpoint_with_prefactor_errors((0.05, 0.05, 0.05, 0.05)),
    )


def test_infinite_rigid_refinement_closes_persistence_and_modal_pairs():
    finite = _finite_rigid_seed()
    nematic = finite.result.nematic.result
    schedule = (
        (10.0, (18, 20)),
        (20.0, (22, 24)),
        (30.0, (26, 28)),
    )
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=schedule,
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=100,
        coexistence_max_iterations=100,
    )

    assert refinement.schedule == schedule
    assert len(refinement.points) == 6
    assert [point.persistence_length for point in refinement.points] == [
        10.0,
        10.0,
        20.0,
        20.0,
        30.0,
        30.0,
    ]
    assert [point.maximum_degree for point in refinement.points] == [
        18,
        20,
        22,
        24,
        26,
        28,
    ]
    assert refinement.finite_roots_converged
    assert refinement.tails_normalizable
    assert refinement.physical_crossings
    assert refinement.modal_cutoff_converged
    assert np.all(refinement.modal_errors < 5e-4)
    assert refinement.status == "wlc_infinite_rigid_refinement_converged"
    assert refinement.continuation_trace.closed
    assert refinement.continuation_trace.retry_count == 0
    for point in refinement.points:
        result = point.root.result
        assert point.root.converged
        assert point.root.transition_direction == "isotropic_to_nematic"
        assert result.isotropic.tail_exponent < 0.0
        assert result.nematic.result.state.spectral_population.tail_exponent < 0.0
        assert result.nematic.result.state.total_order_parameter > 0.0


def test_infinite_rigid_refinement_inserts_geometric_midpoint_after_branch_loss(
    monkeypatch,
):
    finite = _finite_rigid_seed()
    nematic = finite.result.nematic.result
    original = rigid_module.solve_chapter5_wlc_infinite_coexistence
    injected = False

    def fail_first_target_step(**kwargs):
        nonlocal injected
        if kwargs["persistence_length"] == 20.0 and not injected:
            injected = True
            raise RuntimeError("injected ordered-branch loss")
        return original(**kwargs)

    monkeypatch.setattr(
        rigid_module,
        "solve_chapter5_wlc_infinite_coexistence",
        fail_first_target_step,
    )
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=((10.0, (18, 20)), (20.0, (22, 24))),
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=100,
        coexistence_max_iterations=100,
    )

    assert injected
    assert refinement.continuation_trace.closed
    assert refinement.continuation_trace.retry_count == 1
    assert refinement.continuation_trace.inserted_persistence_lengths == (
        pytest.approx(np.sqrt(200.0)),
    )
    assert any(attempt.internal for attempt in refinement.continuation_trace.attempts)


def test_infinite_rigid_refinement_uses_explicit_initial_persistence_provenance(
    monkeypatch,
):
    failed_target = False

    def fail_first_target(**kwargs):
        nonlocal failed_target
        persistence = float(kwargs["persistence_length"])
        if persistence == 20.0 and not failed_target:
            failed_target = True
            raise RuntimeError("injected first-target loss")
        return _fake_infinite_root(kwargs["basis"], persistence, True)

    monkeypatch.setattr(
        rigid_module,
        "solve_chapter5_wlc_infinite_coexistence",
        fail_first_target,
    )
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=((20.0, (18, 20)),),
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=1.5,
        initial_nematic_molecular_density=2.5,
        initial_field_coefficients=np.zeros(9),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )

    trace = refinement.continuation_trace
    assert failed_target
    assert trace.closed
    assert trace.initial_persistence_length == 10.0
    assert trace.initial_maximum_degree == 18
    assert trace.inserted_persistence_lengths == (pytest.approx(np.sqrt(200.0)),)


def test_infinite_rigid_refinement_exposes_fail_closed_trace(monkeypatch):
    def always_lose_branch(**kwargs):
        raise RuntimeError("injected permanent branch loss")

    monkeypatch.setattr(
        rigid_module,
        "solve_chapter5_wlc_infinite_coexistence",
        always_lose_branch,
    )
    with pytest.raises(Chapter5WLCContinuationFailure) as caught:
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=((10.0, (18, 20)),),
            initial_persistence_length=10.0,
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
        )

    trace = caught.value.trace
    assert not trace.closed
    assert trace.attempts[-1].status == "injected permanent branch loss"
    assert not trace.attempts[-1].converged


def test_infinite_rigid_refinement_does_not_swallow_value_error(monkeypatch):
    def reject_invalid_configuration(**kwargs):
        raise ValueError("injected invalid configuration")

    monkeypatch.setattr(
        rigid_module,
        "solve_chapter5_wlc_infinite_coexistence",
        reject_invalid_configuration,
    )
    with pytest.raises(ValueError, match="injected invalid configuration"):
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=((10.0, (18, 20)),),
            initial_persistence_length=10.0,
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
        )


def test_infinite_rigid_refinement_retries_nonconverged_root(monkeypatch):
    lost_once = False

    def lose_target_once(**kwargs):
        nonlocal lost_once
        degree = int(kwargs["basis"].degrees[-1])
        persistence = float(kwargs["persistence_length"])
        if persistence == 20.0 and degree == 22 and not lost_once:
            lost_once = True
            return _fake_infinite_root(kwargs["basis"], persistence, False)
        return _fake_infinite_root(kwargs["basis"], persistence, True)

    monkeypatch.setattr(
        rigid_module,
        "solve_chapter5_wlc_infinite_coexistence",
        lose_target_once,
    )
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=((10.0, (18, 20)), (20.0, (22, 24))),
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=1.5,
        initial_nematic_molecular_density=2.5,
        initial_field_coefficients=np.zeros(9),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )

    assert lost_once
    assert refinement.continuation_trace.closed
    assert refinement.continuation_trace.retry_count == 1
    assert refinement.continuation_trace.inserted_persistence_lengths == (
        pytest.approx(np.sqrt(200.0)),
    )
    assert any(
        attempt.status == "fake_branch_lost" and not attempt.converged
        for attempt in refinement.continuation_trace.attempts
    )


def test_infinite_rigid_refinement_prolongs_modes_before_log_homotopy(
    monkeypatch,
):
    target_failures = 0

    def require_modal_prolongation(**kwargs):
        nonlocal target_failures
        degree = int(kwargs["basis"].degrees[-1])
        persistence = float(kwargs["persistence_length"])
        if persistence == 20.0 and degree == 28 and target_failures < 3:
            target_failures += 1
            return _fake_infinite_root(kwargs["basis"], persistence, False)
        return _fake_infinite_root(kwargs["basis"], persistence, True)

    monkeypatch.setattr(
        rigid_module,
        "solve_chapter5_wlc_infinite_coexistence",
        require_modal_prolongation,
    )
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=((10.0, (18, 20)), (20.0, (28, 30))),
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=1.5,
        initial_nematic_molecular_density=2.5,
        initial_field_coefficients=np.zeros(9),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )

    trace = refinement.continuation_trace
    assert trace.closed
    assert target_failures == 3
    assert trace.inserted_maximum_degrees[:3] == (22, 24, 26)
    assert trace.inserted_persistence_lengths == ()


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        (((20.0, (22, 24)), (10.0, (26, 28))), "persistence"),
        (((10.0, (18, 20)), (20.0, (18, 22))), "nondecreasing"),
        (((10.0, (17, 20)),), "even"),
        (((10.0, (18,)),), "pair"),
    ],
)
def test_infinite_rigid_refinement_rejects_invalid_schedule(schedule, message):
    with pytest.raises(ValueError, match=message):
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=schedule,
            initial_persistence_length=10.0,
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
        )


def test_infinite_rigid_refinement_rejects_meanfield_strength():
    with pytest.raises(ValueError, match="maier_saupe_strength"):
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=((10.0, (18, 20)),),
            initial_persistence_length=10.0,
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            maier_saupe_strength=0.1,
        )


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_infinite_rigid_refinement_rejects_invalid_initial_persistence(value):
    with pytest.raises(ValueError, match="initial_persistence_length"):
        continue_chapter5_wlc_infinite_rigid_refinement(
            schedule=((10.0, (18, 20)),),
            initial_persistence_length=value,
            initial_isotropic_molecular_density=1.9,
            initial_nematic_molecular_density=2.4,
            initial_field_coefficients=np.zeros(9),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
        )


def _full_rigid_refinement():
    finite = _finite_rigid_seed()
    nematic = finite.result.nematic.result
    return continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=(
            (10.0, (18, 20)),
            (20.0, (22, 24)),
            (30.0, (26, 28)),
            (50.0, (36, 40)),
            (70.0, (40, 42)),
            (100.0, (42, 44)),
            (150.0, (52, 56)),
            (200.0, (56, 58)),
            (300.0, (60, 62)),
        ),
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=120,
        coexistence_max_iterations=120,
    )


def test_infinite_rigid_effective_powers_approach_derived_exponents():
    refinement = _full_rigid_refinement()
    low = evaluate_chapter5_wlc_infinite_rigid_effective_powers(
        refinement,
        left_persistence_length=30.0,
        right_persistence_length=100.0,
    )
    high = evaluate_chapter5_wlc_infinite_rigid_effective_powers(
        refinement,
        left_persistence_length=100.0,
        right_persistence_length=300.0,
    )

    assert refinement.modal_cutoff_converged
    assert refinement.physical_crossings
    assert refinement.continuation_trace.closed
    assert any(
        attempt.persistence_length == 300.0
        and attempt.maximum_degree == 62
        and attempt.converged
        for attempt in refinement.continuation_trace.attempts
    )
    assert refinement.points[-1].root.transition_direction == (
        "isotropic_to_nematic"
    )
    assert high.density_power == pytest.approx(0.1658, abs=2e-3)
    assert high.mean_length_power == pytest.approx(0.4765, abs=2e-3)
    assert high.tail_gap_power == pytest.approx(-0.4977, abs=2e-3)
    # The small order defect amplifies last-bit BLAS differences in this
    # two-endpoint logarithmic slope.  Keep a cross-backend regression window;
    # the separately asserted analytic exponent gate remains the science gate.
    assert high.order_defect_power == pytest.approx(-0.9, abs=1e-2)
    assert high.exponent_bounds_satisfied
    assert high.density_power_error < low.density_power_error
    assert high.mean_length_power_error < low.mean_length_power_error
    assert high.tail_gap_power_error < low.tail_gap_power_error
    assert high.right_scaled.density_scaled < low.right_scaled.density_scaled
    assert high.right_scaled.tail_gap_scaled > low.right_scaled.tail_gap_scaled
    assert high.right_scaled.gap_mean_product < low.right_scaled.gap_mean_product
    assert not high.prefactors_converged
    assert (
        high.status
        == "wlc_infinite_rigid_exponents_converged_prefactors_preasymptotic"
    )
    with pytest.raises(ValueError, match="physical crossings"):
        evaluate_chapter5_wlc_infinite_rigid_effective_powers(
            replace(refinement, physical_crossings=False),
            left_persistence_length=100.0,
            right_persistence_length=300.0,
        )
    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter5_wlc_infinite_rigid_effective_powers(
            replace(refinement, tails_normalizable=False),
            left_persistence_length=100.0,
            right_persistence_length=300.0,
        )
    with pytest.raises(ValueError, match="modal cutoff"):
        evaluate_chapter5_wlc_infinite_rigid_effective_powers(
            replace(refinement, modal_cutoff_converged=False),
            left_persistence_length=100.0,
            right_persistence_length=300.0,
        )
