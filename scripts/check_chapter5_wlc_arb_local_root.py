"""Rigorous finite-modal local-root gate for the baseline Chapter 5 binodal."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    certify_chapter5_wlc_arb_local_root,
)


BASELINE_L10_P20_CENTER = np.array(
    [
        1.9715789006159528,
        2.3655134575319896,
        -0.6637579295445922,
        -0.05288006094323031,
        -0.007450535404823409,
        -0.00115576851520927,
        -0.0001783751591893984,
        -2.6542134235240752e-05,
        -3.7817772448405646e-06,
        -5.177732112989061e-07,
        -6.862313706822265e-08,
        -8.866819505954499e-09,
        1.3167241623616368,
    ],
    dtype=float,
)


def main() -> None:
    radii = np.full(BASELINE_L10_P20_CENTER.size, 1e-6)
    certificate = certify_chapter5_wlc_arb_local_root(
        center=BASELINE_L10_P20_CENTER,
        radii=radii,
        maximum_degree=20,
        persistence_length=10.0,
        precision_bits=160,
    )
    relative_image_radius = max(
        max(abs(float(lower)), abs(float(upper))) / radius
        for lower, upper, radius in zip(
            certificate.krawczyk.krawczyk_lower,
            certificate.krawczyk.krawczyk_upper,
            radii,
        )
    )
    root_box = certificate.root_box_enclosure
    print("persistence_length=10")
    print("maximum_degree=20")
    print("dimension=13")
    print("box_radius=1e-06")
    print(f"krawczyk_relative_image_radius={relative_image_radius:.12g}")
    print(f"isotropic_tail_gap_lower={root_box.isotropic_tail_gap_lower:.12g}")
    print(f"nematic_tail_gap_lower={root_box.nematic_tail_gap_lower:.12g}")
    print(
        "residual_interval_certified="
        f"{str(root_box.residual_interval_certified).lower()}"
    )
    print(
        "jacobian_interval_certified="
        f"{str(root_box.jacobian_interval_certified).lower()}"
    )
    print(
        "krawczyk_strictly_inside="
        f"{str(certificate.krawczyk.krawczyk_strictly_inside).lower()}"
    )
    print(
        "finite_modal_unique_root="
        f"{str(certificate.certified_unique).lower()}"
    )
    if (
        not certificate.certified_unique
        or relative_image_radius >= 1.0
        or root_box.isotropic_tail_gap_lower <= 0.0
        or root_box.nematic_tail_gap_lower <= 0.0
    ):
        raise RuntimeError("baseline Arb local-root certificate did not close")
    print("check=passed: baseline finite-modal root exists and is unique")


if __name__ == "__main__":
    main()
