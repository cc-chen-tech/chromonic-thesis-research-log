from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = ROOT / "paper/chapter5-minimal/model-boundary.md"


def test_model_boundary_freezes_the_chapter5_scope_contract():
    text = BOUNDARY.read_text()

    required_phrases = (
        "`beta=1`, `J=0`, `d=1`, and `U=0`",
        "homogeneous, apolar, axisymmetric WLC--Onsager",
        "every integer `n >= 1`",
        "annealed aggregate-length",
        "one conserved molecular-density equation",
        "not quenched independent species",
        "isotropic/nematic binodal",
        "spinodal is not the binodal",
        "Salt",
        "solvent",
        "counterions",
        "crowding",
        "fitted phase offsets",
        "phase-selective tail penalties",
        "continuum angular theorem",
        "global uniqueness",
        "spatially modulated phases",
        "material calibration",
    )
    for phrase in required_phrases:
        assert phrase in text


def test_model_boundary_is_linked_from_the_minimal_paper_indexes():
    for relative_path in (
        "paper/chapter5-minimal/README.md",
        "paper/chapter5-minimal/claim-ledger.md",
    ):
        text = (ROOT / relative_path).read_text()
        assert "[model-boundary.md](model-boundary.md)" in text
