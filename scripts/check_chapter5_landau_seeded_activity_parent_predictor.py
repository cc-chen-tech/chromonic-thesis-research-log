"""Print secant predictor states for activity parent-binodal continuation."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
    diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
    diagnose_chapter5_landau_seeded_activity_stacking_response,
    diagnose_chapter5_landau_seeded_baseline_stacking_shift,
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
    diagnose_chapter5_landau_seeded_two_channel_kN_replay,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )

    interval_index = 1
    interval = tangent.intervals[interval_index]
    target_activity = float(np.sqrt(interval.start.activity * interval.end.activity))
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=target_activity,
        interval_index=interval_index,
    )
    endpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=interval.end.activity,
        interval_index=interval_index,
    )

    print("chapter5_landau_seeded_activity_parent_predictor")
    print(f"prediction_kind={midpoint.prediction_kind}")
    print(f"interval_index={midpoint.interval_index}")
    print(f"activity_start={interval.start.activity:.12g}")
    print(f"target_activity={midpoint.target_activity:.12g}")
    print(f"activity_end={interval.end.activity:.12g}")
    print(f"interpolation_fraction={midpoint.interpolation_fraction:.12g}")
    print(f"state_size={midpoint.state_size}")
    print(f"residual_size={midpoint.residual_size}")
    print(f"length_count={midpoint.length_count}")
    print(f"predicted_nematic_fraction={midpoint.predicted_nematic_fraction:.12g}")
    print(
        "predicted_fractionation_ratio="
        f"{midpoint.predicted_fractionation_ratio:.12g}"
    )
    print(f"predicted_aggregate_density={midpoint.predicted_aggregate_density:.12g}")
    print(
        "min_predicted_isotropic_density="
        f"{np.min(midpoint.predicted_isotropic_aggregate_densities):.12g}"
    )
    print(
        "min_predicted_nematic_density="
        f"{np.min(midpoint.predicted_nematic_aggregate_densities):.12g}"
    )
    print(
        "max_abs_predicted_residual="
        f"{midpoint.max_abs_predicted_residual:.12g}"
    )
    print(f"endpoint_state_error={endpoint.max_endpoint_state_error:.12g}")
    print(f"endpoint_residual_error={endpoint.max_endpoint_residual_error:.12g}")


if __name__ == "__main__":
    main()
