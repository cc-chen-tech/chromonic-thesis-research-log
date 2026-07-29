"""Rigorous finite-modal local-root gate for the baseline Chapter 5 binodal."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    assemble_chapter5_wlc_arb_branch_atlas,
    certify_chapter5_wlc_arb_branch_tube,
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
BASELINE_L10_LOG_PERSISTENCE_TANGENT = np.array(
    [
        -0.5567425010678015,
        -0.3769241168528435,
        -0.06069722838967804,
        -0.027052274169955887,
        -0.007748930761508248,
        -0.0019023896913786481,
        -0.0004120069099709286,
        -7.99467513396703e-05,
        -1.4123766556269414e-05,
        -2.311003255582843e-06,
        -3.5606882157814265e-07,
        -5.236283224396608e-08,
        0.37718627088032053,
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
    tube = certify_chapter5_wlc_arb_branch_tube(
        center=BASELINE_L10_P20_CENTER,
        log_persistence_tangent=BASELINE_L10_LOG_PERSISTENCE_TANGENT,
        remainder_radii=radii,
        maximum_degree=20,
        persistence_length=10.0,
        log_persistence_half_width=1e-5,
        precision_bits=160,
    )
    tube_relative_image_radius = max(
        max(abs(float(lower)), abs(float(upper))) / radius
        for lower, upper, radius in zip(
            tube.krawczyk.krawczyk_lower,
            tube.krawczyk.krawczyk_upper,
            radii,
        )
    )
    atlas = assemble_chapter5_wlc_arb_branch_atlas(
        tubes=(tube,),
        minimum_persistence_length=10.0,
        maximum_persistence_length=300.0,
    )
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
    print("branch_log_persistence_half_width=1e-05")
    print(
        "branch_krawczyk_relative_image_radius="
        f"{tube_relative_image_radius:.12g}"
    )
    print(
        "finite_modal_uniform_branch="
        f"{str(tube.certified_uniform_unique).lower()}"
    )
    first_gap = atlas.first_uncovered_persistence_interval
    if first_gap is None:
        print("first_uncovered_persistence_interval=none")
    else:
        print(
            "first_uncovered_persistence_interval="
            f"{first_gap[0]:.12g},{first_gap[1]:.12g}"
        )
    print(
        "sampled_interval_atlas_complete="
        f"{str(atlas.coverage_complete).lower()}"
    )
    if (
        not certificate.certified_unique
        or not tube.certified_uniform_unique
        or relative_image_radius >= 1.0
        or tube_relative_image_radius >= 1.0
        or root_box.isotropic_tail_gap_lower <= 0.0
        or root_box.nematic_tail_gap_lower <= 0.0
    ):
        raise RuntimeError("baseline Arb local-root certificate did not close")
    print(
        "check=passed: baseline finite-modal root and local branch are unique"
    )


if __name__ == "__main__":
    main()
