# Chapter 6 matched L120 all-degree C4 plus structured P122+ tail

## Result in one sentence

At the authoritative ordered source, the exact finite-`P120` fixed-mass C4
response for every normalized high direction `P16--P240` is
`18.0814803152`; adding the structured infinite-state `P122+` tail along the
same multiplier path gives `3101.19824328`, below the `43782.20959601` target
by a factor of `14.1178`. The remaining gap is the formal implicit correction
from the projected mass multiplier to the full continuum multiplier.

## Why L120 is the matched finite problem

The source field has 30 nonzero coefficients, ending at `P60`. Extending the
source solve to `P120` leaves every coefficient above `P60` exactly zero, while
reducing the projected source residual to

```text
3.03101510588211e-12.
```

For a state projection through `P120`, Gaunt selection permits normalized
high insertions only through `P240`. Therefore

```text
finite state degrees: P0--P120,
finite high directions: P16--P240,
continuum state tail: P122+,
finite high-direction tail: exactly zero above P240.
```

The finite high-direction set contains 113 even degrees and exhausts its
selection support.

## Exact finite fixed-mass C4

The finite high-direction Arb hull was polarized four times and passed to the
exact infinite-chain-length fixed-mass matrix jet. Re-solving the mass
constraint at every Taylor order gives multiplier coefficient bounds

```text
(0.00299685657228110,
 0.529479558579624,
 0.248372615082189,
 6.81115905940533).
```

For comparison, the `P60` coefficients were

```text
(0.00300915398474899,
 0.519483406096697,
 0.237719489494339,
 6.56410670280457).
```

The finite buffer therefore changes the multiplier modestly rather than
creating a new large branch. The matched finite response is

```text
finite_l120_normalized_c4_upper=18.0814803151880
finite_l120_margin_factor=2421.38413629948.
```

The same fixed-mass jet certifies the mass susceptibility lower bound

```text
chi_min=21.1366125435980.
```

This is the interval quantity already used internally to solve each
fixed-mass Taylor coefficient, not a separate floating-point estimate.

## Structured P122+ tail

The angular path comparison retains three blocks:

```text
P0--P60 | P62--P120 | P122+.
```

The first two blocks preserve the finite buffer geometry. The third uses the
dimension-free normalized Legendre operator bound

```text
||Q_a D_l Q_b|| <= 1,
||Q_a sum_(j=1)^4 sigma_j D_(l_j) Q_b|| <= 4.
```

A marked resolvent counts only paths that visit `P122+` and return to the
source endpoint. Its exact infinite-chain-length aggregate coefficients are

```text
(3.48629262091701e-7,
 6.90871437636672e-4,
 3.55014529685680e-1,
 1.28399262064910e1,
 3.52757929362051e2),
```

and its mass coefficients are

```text
(3.17716847772183e-6,
 6.35141846370205e-3,
 3.34813574563937,
 1.77786556788868e2,
 6.46476063041325e3).
```

After C4 normalization,

```text
p122_tail_normalized_c4_upper=3083.11676296457,
finite_plus_tail_normalized_c4_upper=3101.19824327975,
normalized_c4_target=43782.2095960076,
finite_plus_tail_margin_factor=14.1178364494701.
```

Thus the finite matched response and the angular-state tail are both closed
along the `P120` projected fixed-mass multiplier path.

## Why a two-block proof fails

Merging `P0--P120` into one scalar comparison block gives

```text
base comparison =
[[-0.2247148368,   0.9031099280],
 [ 0.9031099280, -749.6442739571]]
```

and the marked tail estimate becomes

```text
normalized C4 upper=104323.811285.
```

This exceeds the target even though the exact finite response is only
`18.0815`. The failure is dependency inflation: one scalar spectral gap erases
the route through the finite `P62--P120` buffer. It is not evidence for a
physical continuum instability.

Similarly, marking every path that leaves `P60`, even with the correct
dimension-free insertion norm, gives `422826.805760`. Finite buffer paths must
be computed as finite paths, not charged to the continuum tail.

## The remaining multiplier correction

At the projected multiplier, the continuum tail leaves a small mass residual
series with the coefficients listed above. The fourth coefficient of the
nonnegative Cauchy square majorant is

```text
[E_*^2]_4
 = 2 e0 e4 + 2 e1 e3 + e2^2
 = 13.5094858773837.
```

If only the leading quadratic stationary correction were retained, its
normalized C4 budget would be

```text
24 [E_*^2]_4 / (2 chi_min M)
    = 2.79310091708049,
```

and the candidate total would be

```text
3101.19824327975 + 2.79310091708049
    = 3103.99134419683.
```

This is strong numerical evidence that the final multiplier correction fits
comfortably inside the remaining budget. It is not yet a theorem. A pointwise
strong-convexity estimate alone does not automatically bound one Taylor
coefficient. The proof still needs a coefficientwise formal-series
majorant, or an equivalent interval Schur recursion, that encloses
susceptibility variation and higher powers of the multiplier displacement.

The checker therefore records

```text
quadratic_legendre_correction_proved=0
full_fixed_mass_multiplier_matched=0
continuum_source_enclosed=0.
```

## Reproduction

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_all_degree_c4_matched_l120_p122.py \
  --mode smoke

PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_all_degree_c4_matched_l120_p122.py \
  --mode full

PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_wlc_arb_matrix_direction.py \
  tests/test_check_chapter6_wlc_all_degree_c4_matched_l120_p122.py
```

Recorded full run:

```text
high_degree_count=113
mass_susceptibility_lower=21.136612543598
finite_l120_normalized_c4_upper=18.081480315188
p122_tail_normalized_c4_upper=3083.11676296457
finite_plus_tail_normalized_c4_upper=3101.19824327975
finite_plus_tail_margin_factor=14.1178364494701
elapsed_seconds=416.53
check=passed
```

## Claim boundary

Established:

- the exact matched finite-`P120`, high-`P16--P240`, fixed-mass C4 response;
- exhaustion of finite Gaunt support above `P240`;
- a positive mass susceptibility lower bound on the same finite path;
- the structured `P122+` all-length angular-state tail along the matched
  projected multiplier;
- the finite-plus-tail projected-multiplier C4 budget with factor `14.1178`
  margin.

Not established:

- a coefficientwise enclosure of the continuum multiplier correction;
- transport of the matched continuum-tail result over the full `P2468` ball;
- the still-running all-cell C2 certificate;
- continuum source closure or continuum coercivity;
- global stability against disconnected or spatially modulated phases.

The next proof target is a scalar formal-series Schur lemma: tail mass
residual coefficients plus a positive susceptibility lower bound imply an
enclosed multiplier displacement and a quadratic-starting Legendre
correction through order four.
