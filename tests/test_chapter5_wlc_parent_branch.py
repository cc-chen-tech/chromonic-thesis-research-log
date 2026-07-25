from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from chromonic.chapter5_wlc_infinite_rigid import (
    Chapter5WLCContinuationTrace,
    Chapter5WLCInfiniteRigidPoint,
    Chapter5WLCInfiniteRigidRefinement,
)
from chromonic.chapter5_wlc_parent_branch import (
    evaluate_chapter5_wlc_infinite_parent_branch,
)


def _root(rho_i: float, rho_n: float, residual: float = 1e-9):
    isotropic = SimpleNamespace(
        mean_length=2.0,
        tail_exponent=-0.7,
    )
    nematic_state = SimpleNamespace(
        mean_length=3.0,
        total_order_parameter=0.65,
        spectral_population=SimpleNamespace(tail_exponent=-0.35),
    )
    return SimpleNamespace(
        converged=True,
        transition_direction="isotropic_to_nematic",
        result=SimpleNamespace(
            isotropic_molecular_density=rho_i,
            nematic_molecular_density=rho_n,
            isotropic=isotropic,
            nematic=SimpleNamespace(
                result=SimpleNamespace(state=nematic_state),
            ),
            tails_normalizable=True,
            max_abs_residual=residual,
        ),
    )


def _refinement() -> Chapter5WLCInfiniteRigidRefinement:
    schedule = ((10.0, (18, 20)), (20.0, (22, 24)))
    points = []
    for persistence, degrees in schedule:
        rho_i = 1.90 + 0.002 * persistence
        rho_n = 2.40 + 0.001 * persistence
        for degree in degrees:
            root = _root(rho_i, rho_n)
            points.append(
                Chapter5WLCInfiniteRigidPoint(
                    persistence_length=persistence,
                    maximum_degree=degree,
                    root=root,
                    isotropic_molecular_density=rho_i,
                    nematic_molecular_density=rho_n,
                    nematic_mean_length=3.0,
                    tail_gap=0.35,
                    order_parameter_defect=0.35,
                )
            )
    return Chapter5WLCInfiniteRigidRefinement(
        schedule=schedule,
        points=tuple(points),
        modal_errors=np.array([1e-4, 2e-4]),
        modal_tolerance=5e-4,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        finite_roots_converged=True,
        tails_normalizable=True,
        physical_crossings=True,
        modal_cutoff_converged=True,
        continuation_trace=Chapter5WLCContinuationTrace(
            attempts=(),
            inserted_persistence_lengths=(),
            inserted_maximum_degrees=(),
            retry_count=0,
            closed=True,
        ),
        status="wlc_infinite_rigid_refinement_converged",
    )


def _parent_residual(root, parent_molecular_density, nematic_fraction, **_):
    rho_i = root.result.isotropic_molecular_density
    rho_n = root.result.nematic_molecular_density
    lever = (
        (1.0 - nematic_fraction) * rho_i
        + nematic_fraction * rho_n
        - parent_molecular_density
    )
    maximum = max(root.result.max_abs_residual, abs(lever))
    return SimpleNamespace(
        max_abs_residual=maximum,
        lever_residual=lever,
        closed=maximum < 2e-5,
    )


def test_fixed_parent_branch_is_exact_schur_reduction(monkeypatch):
    import chromonic.chapter5_wlc_parent_branch as module

    monkeypatch.setattr(
        module,
        "evaluate_chapter5_wlc_infinite_parent_residual",
        _parent_residual,
    )
    refinement = _refinement()
    branch = evaluate_chapter5_wlc_infinite_parent_branch(
        refinement,
        parent_molecular_density=2.0,
        residual_tolerance=2e-5,
    )

    assert branch.parent_molecular_density == 2.0
    assert branch.closed
    assert branch.status == "chapter5_wlc_infinite_parent_branch_closed"
    assert len(branch.points) == len(refinement.schedule)
    assert [point.maximum_degree for point in branch.points] == [20, 24]
    assert [point.persistence_length for point in branch.points] == [10.0, 20.0]
    for point in branch.points:
        assert 0.0 < point.nematic_fraction < 1.0
        assert point.isotropic_fraction == pytest.approx(
            1.0 - point.nematic_fraction
        )
        assert point.reconstructed_parent_molecular_density == pytest.approx(2.0)
        assert abs(point.lever_residual) < 1e-14
        assert point.isotropic_tail_gap > 0.0
        assert point.nematic_tail_gap > 0.0
        assert point.transition_direction == "isotropic_to_nematic"
        assert point.modal_error < refinement.modal_tolerance
        assert point.closed


def test_fixed_parent_branch_fails_closed_outside_any_tie_line(monkeypatch):
    import chromonic.chapter5_wlc_parent_branch as module

    monkeypatch.setattr(
        module,
        "evaluate_chapter5_wlc_infinite_parent_residual",
        _parent_residual,
    )
    refinement = _refinement()
    first = refinement.points[1]
    bad = replace(
        first,
        isotropic_molecular_density=2.01,
        root=_root(2.01, first.nematic_molecular_density),
    )
    changed = replace(
        refinement,
        points=(refinement.points[0], bad) + refinement.points[2:],
    )

    with pytest.raises(ValueError, match="outside the coexistence tie line"):
        evaluate_chapter5_wlc_infinite_parent_branch(
            changed,
            parent_molecular_density=2.0,
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"finite_roots_converged": False}, "finite roots"),
        ({"tails_normalizable": False}, "normalizable tails"),
        ({"physical_crossings": False}, "physical crossings"),
        ({"modal_cutoff_converged": False}, "modal cutoff"),
    ],
)
def test_fixed_parent_branch_rejects_unclosed_refinement(change, message):
    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_wlc_infinite_parent_branch(
            replace(_refinement(), **change),
            parent_molecular_density=2.0,
        )
