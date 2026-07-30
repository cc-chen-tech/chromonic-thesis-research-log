# Chapter 6 P2468 all-degree C4 with a matched fixed-mass tail

## Result

The structured `P122+` angular-state tail and its continuum mass correction
have now been transported over the complete 478-leaf physical `P2468` ball.
This removes the source-point restriction of the earlier matched
`P120/P122+` certificate.

The final uniform fourth-response bound is

```text
finite P0--P120 C4 upper                  =   206.730017626985
structured P122+ C4 upper                 =  8891.78159946612
finite plus tail                          =  9098.51161709310
fixed-mass Schur correction               = 14137.1740312436
fixed-mass total C4 upper                 = 23235.6856483367
normalized C4 target                      = 43782.2095960076
fixed-mass target margin factor           =     1.88426587700638
```

Thus the complete angular tail remains below the C4 budget after the scalar
mass multiplier is rematched at every point of the low-mode ball.

The same marked jet and Schur recursion also close the lower orders:

```text
fixed-mass P122+ C2 tail upper             =    0.437978662446351
finite plus fixed-mass P122+ C3 upper      =  223.075121655141
normalized C2 target                       = 4440.11965684677
normalized C3 target                       = 10910.7345998844
```

The C2 number is only the angular-state tail and must still be added to the
finite all-cell C2 maximum. The C3 number already includes the finite P0--P120
maximum and therefore closes the full fixed-mass C3 response over the ball.

## Enriched P2468 cover

Every one of the 478 retained cells was recomputed with the same 128-bit Arb
fixed-mass path used for C3/C4. In addition to the response constants, each
record now carries:

- the source and fixed-mass spectral-gap lower bounds;
- the all-length mass-susceptibility lower bound;
- the generator and scalar-multiplier displacement bounds;
- absolute upper bounds for multiplier coefficients one through four.

The global replay gives

```text
retained leaves                            = 478
failed leaves                              = 0
maximum normalized C3 upper                = 160.000417982774
maximum normalized C4 upper                = 206.730017626985
minimum fixed-mass spectral gap             = 0.176772957039595
minimum mass susceptibility                 = 14.0232401244964
maximum generator displacement              = 0.0379418796714541
maximum scalar multiplier displacement      = 0.0100000000810661
maximum C4 multiplier coefficient uppers    =
  (0.0930847523327705, 1.36343943313548,
   7.36293567675111, 81.8932859557171)
```

Componentwise extrema may occur on different cells. Using all of them
simultaneously is therefore conservative and gives one valid envelope for the
whole union.

## Dimension-free moment lemma

Let

```text
B(t) = B0 + B1 t + ... + B4 t^4,
B0 <= -g I,
||Bj|| <= bj.
```

The noncommuting Duhamel expansion has a positive scalar norm majorant:

```text
||[t^r] exp(n B(t))||
  <= [t^r] exp(-n g + n sum_(j=1)^4 bj t^j).        (1)
```

Summing (1) over every integer chain length gives simultaneous,
dimension-free bounds for all raw moments `L0--L5` through Taylor order four.
The implementation evaluates the scalar sum with the existing exact Arb
resolvent-polynomial identities. A noncommuting `2 x 2` regression checks
every `L0--L5`, `C0--C4` coefficient against this majorant.

For the complete ball,

```text
b = (4 + |lambda1|, |lambda2|, |lambda3|, |lambda4|).
```

The first term uses the exact operator fact that normalized Legendre
multiplication has norm at most one, so a signed sum of four high directions
has norm at most four. No angular-dimension or Frobenius factor appears.

## Fixed-mass Schur lift

The marked tail creates a small positive base mass residual. Monotonicity in a
positive scalar multiplier shift gives

```text
0 <= delta lambda0 <= 5.60864387999248e-7.
```

The minimum susceptibility remains positive throughout this bracket. The
coefficientwise scalar mass equation then recursively bounds the directional
multiplier correction through fourth order. Substitution into the Legendre
transform cancels the stationary linear term and yields the Schur correction
printed above.

The checker records

```text
full P2468 projected-multiplier C4 enclosed = 1
scalar length-moment majorant enclosed      = 1
base multiplier shift bracket enclosed      = 1
fixed-mass Schur correction enclosed        = 1
fixed-mass P122+ C2 tail enclosed            = 1
full P2468 fixed-mass C3 enclosed            = 1
full fixed-mass multiplier matched          = 1
continuum source enclosed                    = 0
continuum coercivity                         = 0
```

## Reproduction

The enriched checkpoint is stored in

```text
data/processed/chapter6-all-degree-c34/
```

Run:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c34_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-all-degree-c34/chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c4_p2468_tail.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-all-degree-c34/chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz
```

## Claim boundary

Established:

- complete finite `P0--P120` all-degree C3/C4 over the physical `P2468` ball;
- a structured infinite `P122+` angular-state C4 tail over the same ball;
- the corresponding fixed-mass C2 tail and complete fixed-mass C3 response;
- exact all-chain-length scalar moment majorants through `L5/C4`;
- transport of the continuum mass multiplier over the full low-mode ball;
- a fixed-mass C4 total below target with factor `1.8843` margin.

Not established:

```text
complete all-cell C2 ledger              = 0
full P16+ multihigh sector               = 0
finite low source block P10/P12 closure  = 0
continuum source enclosed                = 0
continuum coercivity                     = 0
```

The remote C2 cover remains in progress. Separately, the continuum source
theorem still needs an outward low-response enclosure; the existing
source-specific `O(L^-5)` Sobolev residual alone does not supply it.
