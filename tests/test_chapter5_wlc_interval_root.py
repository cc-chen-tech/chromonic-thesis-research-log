from decimal import Decimal

from chromonic.chapter5_wlc_interval_root import certify_krawczyk_root


def _simple_root_arguments():
    return dict(
        center_residual=(Decimal("0"),),
        center_inverse=((Decimal("1"),),),
        jacobian_lower=((Decimal("0.99"),),),
        jacobian_upper=((Decimal("1.01"),),),
        box_radii=(Decimal("0.1"),),
        tail_gap_lower=Decimal("0.2"),
    )


def test_krawczyk_certificate_proves_a_synthetic_simple_root_unique():
    certificate = certify_krawczyk_root(**_simple_root_arguments())

    assert certificate.certified_unique
    assert certificate.krawczyk_strictly_inside
    assert certificate.tail_gap_positive
    assert certificate.krawczyk_lower == (Decimal("-0.001"),)
    assert certificate.krawczyk_upper == (Decimal("0.001"),)
    assert certificate.status == "krawczyk_unique_root_certified"


def test_krawczyk_certificate_fails_closed_for_repeated_root_or_non_inclusion():
    repeated = certify_krawczyk_root(
        center_residual=(Decimal("0"),),
        center_inverse=((Decimal("1"),),),
        jacobian_lower=((Decimal("0"),),),
        jacobian_upper=((Decimal("2"),),),
        box_radii=(Decimal("0.1"),),
        tail_gap_lower=Decimal("0.2"),
    )
    non_inclusion = certify_krawczyk_root(
        center_residual=(Decimal("0.2"),),
        center_inverse=((Decimal("1"),),),
        jacobian_lower=((Decimal("1"),),),
        jacobian_upper=((Decimal("1"),),),
        box_radii=(Decimal("0.1"),),
        tail_gap_lower=Decimal("0.2"),
    )

    assert not repeated.certified_unique
    assert repeated.status == "krawczyk_not_strictly_inside"
    assert not non_inclusion.certified_unique
    assert non_inclusion.status == "krawczyk_not_strictly_inside"


def test_krawczyk_certificate_fails_closed_when_an_enclosure_is_missing():
    certificate = certify_krawczyk_root(
        center_residual=(Decimal("0"),),
        center_inverse=((Decimal("1"),),),
        jacobian_lower=None,
        jacobian_upper=None,
        box_radii=(Decimal("0.1"),),
        tail_gap_lower=None,
    )

    assert not certificate.certified_unique
    assert not certificate.directed_rounding_closed
    assert certificate.status == "missing_enclosure"


def test_krawczyk_certificate_propagates_an_interval_center_residual():
    certificate = certify_krawczyk_root(
        center_residual=None,
        center_residual_lower=(Decimal("-0.001"),),
        center_residual_upper=(Decimal("0.002"),),
        center_inverse=((Decimal("1"),),),
        jacobian_lower=((Decimal("1"),),),
        jacobian_upper=((Decimal("1"),),),
        box_radii=(Decimal("0.01"),),
        tail_gap_lower=Decimal("0.2"),
    )

    assert certificate.certified_unique
    assert certificate.center_residual_enclosed
    assert certificate.krawczyk_lower == (Decimal("-0.002"),)
    assert certificate.krawczyk_upper == (Decimal("0.001"),)


def test_krawczyk_certificate_rejects_malformed_center_residual_interval():
    certificate = certify_krawczyk_root(
        center_residual=None,
        center_residual_lower=(Decimal("0.01"),),
        center_residual_upper=(Decimal("-0.01"),),
        center_inverse=((Decimal("1"),),),
        jacobian_lower=((Decimal("1"),),),
        jacobian_upper=((Decimal("1"),),),
        box_radii=(Decimal("0.1"),),
        tail_gap_lower=Decimal("0.2"),
    )

    assert not certificate.certified_unique
    assert certificate.status == "invalid_enclosure"
