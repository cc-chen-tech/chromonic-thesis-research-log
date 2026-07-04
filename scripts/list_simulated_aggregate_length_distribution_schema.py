"""List simulated aggregate-length distribution schema status."""

from pathlib import Path

from chromonic.observables import load_simulated_aggregate_length_distribution_csv


DEFAULT_SCHEMA = Path("data/observables/simulated_aggregate_length_distribution_schema.csv")


def main() -> None:
    records = load_simulated_aggregate_length_distribution_csv(DEFAULT_SCHEMA)
    print("simulated_aggregate_length_distribution_schema")
    print(f"schema_file={DEFAULT_SCHEMA}")
    print(f"record_count={len(records)}")
    print()
    print(
        "columns=label,system,model,concentration_wt_percent,temperature_K,"
        "cluster_length,cluster_count,frame_start_ns,frame_end_ns,source,notes"
    )
    if not records:
        print("status=header_only_no_numeric_distribution")


if __name__ == "__main__":
    main()
