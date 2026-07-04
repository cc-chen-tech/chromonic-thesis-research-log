"""Summarize simulated aggregate-length cluster-count records."""

from pathlib import Path

from chromonic.observables import (
    load_simulated_aggregate_length_distribution_csv,
    summarize_simulated_aggregate_length_distribution,
)


DEFAULT_DISTRIBUTION = Path("data/observables/simulated_aggregate_length_distribution_schema.csv")


def main() -> None:
    records = load_simulated_aggregate_length_distribution_csv(DEFAULT_DISTRIBUTION)
    print("simulated_aggregate_length_distribution_summary")
    print(f"distribution_file={DEFAULT_DISTRIBUTION}")
    print(f"record_count={len(records)}")

    if not records:
        print("summary_status=no_records")
        return

    summary = summarize_simulated_aggregate_length_distribution(records)
    print(f"label={summary.label}")
    print(f"system={summary.system}")
    print(f"model={summary.model}")
    print(f"concentration_wt_percent={summary.concentration_wt_percent:.12g}")
    print(f"temperature_K={summary.temperature_K:.12g}")
    print(f"total_clusters={summary.total_clusters}")
    print(f"total_molecules={summary.total_molecules}")
    print(f"weighted_average_length={summary.weighted_average_length:.12g}")
    print(f"max_cluster_length={summary.max_cluster_length}")
    print(f"frame_start_ns={summary.frame_start_ns:.12g}")
    print(f"frame_end_ns={summary.frame_end_ns:.12g}")


if __name__ == "__main__":
    main()
