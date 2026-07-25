from __future__ import annotations

from dataclasses import replace

import pytest

from chromonic.chapter5_wlc_angular_error_certificate import (
    Chapter5WLCObservableAngularErrorInput,
    certify_chapter5_wlc_angular_error,
)


def _observable_inputs():
    return (
        Chapter5WLCObservableAngularErrorInput(
            name="rho_I",
            center_value=1.97158,
            root_lipschitz_bound=1.0,
            direct_tail_error_bound=2e-6,
            enclosure_certified=True,
        ),
        Chapter5WLCObservableAngularErrorInput(
            name="rho_N",
            center_value=2.36551,
            root_lipschitz_bound=1.0,
            direct_tail_error_bound=3e-6,
            enclosure_certified=True,
        ),
        Chapter5WLCObservableAngularErrorInput(
            name="tail_gap_N",
            center_value=0.37001,
            root_lipschitz_bound=0.5,
            direct_tail_error_bound=1e-6,
            enclosure_certified=True,
        ),
        Chapter5WLCObservableAngularErrorInput(
            name="phi_N",
            center_value=0.07215,
            root_lipschitz_bound=4.0,
            direct_tail_error_bound=2e-6,
            enclosure_certified=True,
        ),
    )


def _closed_arguments():
    return dict(
        persistence_length=10.0,
        retained_maximum_degree=100,
        source_tail_bound=2e-6,
        complete_residual_tail_bound=3e-6,
        complete_inverse_norm_bound=5.0,
        complete_jacobian_variation_bound=0.01,
        proposed_root_radius=3e-5,
        isotropic_tail_gap_center=0.6979,
        nematic_tail_gap_center=0.3700,
        isotropic_tail_gap_lipschitz_bound=0.2,
        nematic_tail_gap_lipschitz_bound=0.5,
        isotropic_tail_gap_direct_error_bound=1e-6,
        nematic_tail_gap_direct_error_bound=1e-6,
        observable_inputs=_observable_inputs(),
        source_tail_certified=True,
        residual_tail_certified=True,
        complete_inverse_certified=True,
        jacobian_variation_certified=True,
        tail_gap_enclosures_certified=True,
    )


def test_angular_error_certificate_closes_radii_and_observables():
    result = certify_chapter5_wlc_angular_error(**_closed_arguments())

    assert result.contraction_bound == pytest.approx(0.05)
    assert result.root_displacement_bound == pytest.approx(
        5.0 * (2e-6 + 3e-6) / (1.0 - 0.05)
    )
    assert result.root_displacement_bound < result.proposed_root_radius
    assert result.radii_inequality_closed
    assert result.isotropic_tail_gap_lower_bound > 0.0
    assert result.nematic_tail_gap_lower_bound > 0.0
    assert {bound.name for bound in result.observable_bounds} == {
        "rho_I",
        "rho_N",
        "tail_gap_N",
        "phi_N",
    }
    assert all(bound.absolute_error_bound > 0.0 for bound in result.observable_bounds)
    assert result.angular_error_certified
    assert result.status == "chapter5_wlc_angular_error_certified"


@pytest.mark.parametrize(
    "flag",
    (
        "source_tail_certified",
        "residual_tail_certified",
        "complete_inverse_certified",
        "jacobian_variation_certified",
        "tail_gap_enclosures_certified",
    ),
)
def test_angular_error_certificate_fails_closed_without_one_enclosure(flag):
    arguments = _closed_arguments()
    arguments[flag] = False
    result = certify_chapter5_wlc_angular_error(**arguments)

    assert result.radii_inequality_closed
    assert not result.angular_error_certified
    assert result.status == "chapter5_wlc_angular_error_open"


def test_angular_error_certificate_rejects_noncontractive_jacobian_bound():
    arguments = _closed_arguments()
    arguments["complete_jacobian_variation_bound"] = 0.2
    result = certify_chapter5_wlc_angular_error(**arguments)

    assert result.contraction_bound >= 1.0
    assert not result.radii_inequality_closed
    assert not result.angular_error_certified


def test_angular_error_certificate_fails_closed_for_uncertified_observable():
    arguments = _closed_arguments()
    observables = list(_observable_inputs())
    observables[0] = replace(observables[0], enclosure_certified=False)
    arguments["observable_inputs"] = tuple(observables)
    result = certify_chapter5_wlc_angular_error(**arguments)

    assert not result.observables_certified
    assert not result.angular_error_certified


@pytest.mark.parametrize(
    ("replacement", "error"),
    (
        ({"persistence_length": 0.0}, ValueError),
        ({"retained_maximum_degree": 99}, ValueError),
        ({"source_tail_bound": -1e-6}, ValueError),
        ({"proposed_root_radius": 0.0}, ValueError),
        ({"source_tail_certified": 1}, TypeError),
        ({"observable_inputs": ()}, ValueError),
    ),
)
def test_angular_error_certificate_rejects_invalid_inputs(replacement, error):
    arguments = _closed_arguments()
    arguments.update(replacement)
    with pytest.raises(error):
        certify_chapter5_wlc_angular_error(**arguments)
