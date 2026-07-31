# Chapter 6 finite-band source audit

## Scope

This audit closes only the finite, axisymmetric, zero-high-base modal evidence
for the even Legendre modes `P10,P12,...,P240`. It does not establish a finite
L200 response theorem, a nonlinear source, continuum coercivity, or a
full-sphere result.

## Completed modal computation

The two protected computation shards contain respectively 63 records
(`P10..P134`) and 53 records (`P136..P240`). Their SHA256 values are

```text
95ba553a758c69f864fb841cd6f4e82f808a48adcdc4e332351a44652b1d0150
37a3f42c5a538b280ef08b6fd5bed0f59fc6cf04bdfa1cf2570248973425982f
```

Exact-key replay finds 116 unique degrees, no missing or duplicate degree, no
foreign or failed row, and no interaction-weight mismatch. The canonicalized
artifact is

```text
data/processed/chapter6-finite-band-source/chapter6_finite_band_source_v1.jsonl.gz
canonical SHA256 = 1654f1c50253f089f5609942be7032d4611b327acd5e232a4ac6be3f05929fff
gzip SHA256      = 8aa281ad64b8263b74bdc6147511a1760d95a23f95636f568bd116588f698d6a
```

The authoritative modal replay prints all broader claim flags as false.

## Source-state audit

The original checkpoint key hashed platform-dependent generator bytes. It was
not accepted merely because each row was numerically enclosed. A separate
source reconstruction exported all 100 binary64 L200 field coefficients and
recomputed the platform-independent projected-state fingerprint:

```text
remote L200 modal state = 58ad5621527f9e4976c4579108d1bbc7c918255f0dea42c6363ea8297aefef80
clean local L200 state  = 27863b3c95d3dd10cee46b90288cdc79013e936ac3ab86661254017d2151b0f9
P2468 L60 leaf source = 6c481ee7548087770d4ad8507703c98d733c62a99c5da34f1b595e2e3297dc0f
```

The two L200 solves have the same molecular density, but their exact
multiplier/field states differ at binary64 level. A later audit also found that
the P10/P12 workers use an L120 continuation root whose source fingerprint was
not recorded in either artifact, while the 478-leaf P2468 cover uses L60.
Therefore the old combined C1 value is a mixed-source diagnostic. Neither it
nor the remote modal artifact is a same-source response certificate for the
clean local L200 solve.

The immutable provenance manifest binds the remote source snapshot, the two
raw checkpoint hashes, the legacy key, the computation commit, the physical
parameters, and every false claim boundary. Migration is permitted only for
those exact bytes.

## Closed and open gates

Closed:

```text
exact P10-P240 modal record coverage             = 1
every recorded interval enclosure                = 1
source snapshot and checkpoint provenance        = 1
canonical artifact hash replay                    = 1
```

Open:

```text
fixed-mass PSD and energy-whitening identity      = 0
same-operator response identity                   = 0
low residual in the interaction-energy norm       = 0
same-source L200 Taylor cross response             = 0
single-source P2468/P10/P12 C1                     = 0
finite L200 linear response theorem                = 0
finite L200 nonlinear source theorem               = 0
nonzero P10 base                                   = 0
nonzero P12-plus base                              = 0
continuum source                                   = 0
continuum coercivity                               = 0
full sphere                                        = 0
```

The P242-plus tail and exterior-cross numbers remain diagnostics and do not
enter the finite L200 determinant or correction bounds.

## Reproduction

```bash
PYTHONPATH=src:. ../../.venv/bin/python \
  scripts/check_chapter6_wlc_finite_band_source_response.py --mode modal

../../.venv/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_finite_band_source_response.py
```

The next mathematical gate is a source-state transport theorem, or a direct
same-state L200 recomputation of the missing identities. Starting higher
angular grids does not close this gate.
