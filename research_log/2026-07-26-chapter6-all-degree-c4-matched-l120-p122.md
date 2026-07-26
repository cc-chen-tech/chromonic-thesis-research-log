# Chapter 6 matched L120 all-degree C4 plus structured P122+ tail

## Result in one sentence

At the authoritative ordered source, the exact finite-`P120` fixed-mass C4
response for every normalized high direction `P16--P240` is
`18.0814803152`; adding the structured infinite-state `P122+` tail along the
same multiplier path gives `3101.19824328`, below the `43782.20959601` target
by a factor of `14.1178`. A coefficientwise Schur recursion and a base
multiplier interval bracket also close the full continuum mass multiplier,
conditional on the current projected source field.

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

## Coefficientwise multiplier Schur correction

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

The quadratic number is only a diagnostic: a pointwise strong-convexity
estimate alone does not bound one Taylor coefficient. The implemented proof
instead uses exact Arb length-moment jets `L0--L5`. After the constant mass
residual has been removed, the multiplier displacement has zero constant
coefficient and the mass equation is triangular:

```text
0 = E + sum_(j=1)^4 (-delta lambda)^j L_(j+1) / j! + O(t^5).
```

Isolating `chi_min` gives a coefficientwise Schur recursion. Substitution of
the same mass equation into the Legendre transform cancels the linear
multiplier term exactly:

```text
Delta F
 = -(delta lambda)^2 L2 / 2
   +(delta lambda)^3 L3 / 3
   -(delta lambda)^4 L4 / 8
   +O(t^5).
```

The authoritative majorant gives

```text
|delta lambda_1| <= 0.000300497404153208,
|delta lambda_2| <= 0.158442751195218,
|delta lambda_3| <= 8.43737082625101,
|delta lambda_4| <= 310.556230869426,

normalized Schur C4 correction <= 2.78844916660535,
full-multiplier total C4 <= 3103.98669244636.
```

Thus the directional order-one through order-four multiplier correction is
coefficientwise enclosed, including susceptibility variation and all
multiplier powers that can contribute through fourth order.

The projected path has a nonzero constant tail mass residual
`e0=3.1772e-6`. A positive multiplier shift decreases mass monotonically.
The continuum spectral gap gives

```text
L3 <= 1743.16073536956,
M(0)-M(d) >= chi_min d - L3 d^2/2.
```

The smaller root that removes `e0` is enclosed by

```text
0 <= delta lambda_0 <= 1.50316809973768e-7.
```

This entire interval is subtracted from the finite generator diagonal before
recomputing the Arb `L2--L5` jets. The marked tail moments decrease under a
positive scalar shift, so their source-point majorants remain valid over the
same interval. The transported Schur result gives the values above and closes
the full continuum mass multiplier for the retained source field.

The checker records

```text
quadratic_legendre_correction_proved=1
directional_schur_at_projected_base_enclosed=1
base_multiplier_shift_bracket_enclosed=1
continuum_base_multiplier_shift_transported=1
full_fixed_mass_multiplier_matched=1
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
  tests/test_chapter6_wlc_length_moment_jet.py \
  tests/test_chapter6_wlc_multiplier_schur.py \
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
schur_multiplier_displacement_coefficient_uppers=
  (0.0, 0.000300497404153208, 0.158442751195218,
   8.43737082625101, 310.556230869426)
schur_normalized_c4_correction_upper=2.78844916660535
schur_candidate_total_normalized_c4_upper=3103.98669244636
directional_schur_at_projected_base_enclosed=1
base_third_length_moment_global_upper=1743.16073536956
base_multiplier_shift_upper=1.50316809973768e-7
base_multiplier_shift_bracket_enclosed=1
continuum_base_multiplier_shift_transported=1
full_fixed_mass_multiplier_matched=1
elapsed_seconds=1019.93
check=passed
```

Focused regression: `23 passed`.

Full Chapter 6 regression:

```text
1075 passed, 1 skipped, 28 subtests passed in 1554.27s
```

## Claim boundary

Established:

- the exact matched finite-`P120`, high-`P16--P240`, fixed-mass C4 response;
- exhaustion of finite Gaunt support above `P240`;
- a positive mass susceptibility lower bound on the same finite path;
- the structured `P122+` all-length angular-state tail along the matched
  projected multiplier;
- the finite-plus-tail projected-multiplier C4 budget with factor `14.1178`
  margin;
- exact all-length raw moment jets `L0--L5`;
- the coefficientwise scalar Schur lemma and directional multiplier
  displacement through order four;
- a monotone interval bracket for the constant base multiplier shift;
- interval transport of `L2--L5` over that bracket and closure of the full
  continuum mass multiplier, conditional on the current projected source
  field.

Not established:

- transport of the matched continuum-tail result over the full `P2468` ball;
- the still-running all-cell C2 certificate;
- continuum source closure or continuum coercivity;
- global stability against disconnected or spatially modulated phases.

The next proof target is no longer the scalar mass multiplier. It is transport
of the matched C4 certificate over the `P2468` ball and, separately, closure
of the continuum source field beyond the current projected source.
