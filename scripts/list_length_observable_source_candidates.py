"""List literature/simulation candidates for aggregate-length observables."""

from pathlib import Path

from chromonic.observables import load_length_observable_source_candidates_csv


DEFAULT_CANDIDATES = Path("data/observables/literature_length_source_candidates.csv")


def main() -> None:
    candidates = load_length_observable_source_candidates_csv(DEFAULT_CANDIDATES)
    print("length_observable_source_candidates")
    print(f"candidate_file={DEFAULT_CANDIDATES}")
    print()
    print("label\tsystem\tmethod\tobservable_kind\textraction_status\tis_direct_average_length\tsource_url")
    for candidate in candidates:
        print(
            f"{candidate.label}\t"
            f"{candidate.system}\t"
            f"{candidate.method}\t"
            f"{candidate.observable_kind}\t"
            f"{candidate.extraction_status}\t"
            f"{candidate.is_direct_average_length}\t"
            f"{candidate.source_url}"
        )


if __name__ == "__main__":
    main()
