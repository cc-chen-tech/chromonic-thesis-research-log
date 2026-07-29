import pytest

from scripts import check_chapter5_wlc_arb_full_sphere_finite as checker
from scripts import (
    check_chapter5_wlc_arb_full_sphere_exact_gaunt as exact_checker,
)


def test_finite_full_sphere_provenance_binds_the_complete_l12_configuration():
    provenance = checker.evaluate_chapter5_wlc_arb_finite_provenance(
        source_cache_signature="a" * 64,
        source_maximum_degree=400,
        requested_maximum_degree=12,
        represented_maximum_degree=12,
        polar_quadrature_order=32,
        azimuthal_quadrature_order=96,
        precision_bits=128,
        signed_orders=tuple(range(-12, 13)),
    )

    assert provenance.closed
    assert provenance.requested_maximum_degree == 12
    assert provenance.represented_maximum_degree == 12
    assert provenance.polar_quadrature_order == 32
    assert provenance.azimuthal_quadrature_order == 96
    assert provenance.precision_bits == 128
    assert provenance.signed_orders == tuple(range(-12, 13))
    assert provenance.quadrature_schedule_sufficient
    assert len(provenance.evaluator_signature) == 64


def test_finite_full_sphere_provenance_rejects_degree_aliasing():
    with pytest.raises(ValueError, match="represented maximum degree"):
        checker.evaluate_chapter5_wlc_arb_finite_provenance(
            source_cache_signature="a" * 64,
            source_maximum_degree=400,
            requested_maximum_degree=16,
            represented_maximum_degree=12,
            polar_quadrature_order=40,
            azimuthal_quadrature_order=120,
            precision_bits=128,
            signed_orders=tuple(range(-12, 13)),
        )


def test_finite_full_sphere_provenance_rejects_old_l12_quadrature_for_l16():
    with pytest.raises(ValueError, match="quadrature schedule"):
        checker.evaluate_chapter5_wlc_arb_finite_provenance(
            source_cache_signature="a" * 64,
            source_maximum_degree=400,
            requested_maximum_degree=16,
            represented_maximum_degree=16,
            polar_quadrature_order=32,
            azimuthal_quadrature_order=96,
            precision_bits=128,
            signed_orders=tuple(range(-16, 17)),
        )


@pytest.mark.parametrize(
    "signed_orders",
    [
        tuple(range(-12, 12)),
        tuple(range(-12, 13)) + (12,),
        tuple(reversed(range(-12, 13))),
    ],
)
def test_finite_full_sphere_provenance_rejects_bad_signed_order_inventory(
    signed_orders,
):
    with pytest.raises(ValueError, match="signed_orders"):
        checker.evaluate_chapter5_wlc_arb_finite_provenance(
            source_cache_signature="a" * 64,
            source_maximum_degree=400,
            requested_maximum_degree=12,
            represented_maximum_degree=12,
            polar_quadrature_order=32,
            azimuthal_quadrature_order=96,
            precision_bits=128,
            signed_orders=signed_orders,
        )


def test_exact_gaunt_source_configuration_rejects_old_l12_grid_for_l16():
    with pytest.raises(ValueError, match="quadrature schedule"):
        exact_checker.evaluate_chapter5_wlc_arb_exact_gaunt_source_configuration(
            maximum_degree=16,
            polar_quadrature_order=32,
            azimuthal_quadrature_order=96,
            precision_bits=128,
        )
