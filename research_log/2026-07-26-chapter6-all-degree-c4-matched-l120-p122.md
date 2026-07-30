# Chapter 6 matched L120 all-degree C4 plus structured P122+ tail

## Result in one sentence

At the authoritative ordered source, the exact finite-`P120` fixed-mass C4
response for every normalized high direction `P16--P240`, uniformly over the
certified base-multiplier interval, is `18.0818392702`; adding the structured
infinite-state `P122+` tail gives `3101.20829900`, below the
`43782.20959601` target by a factor of `14.1178`. A coefficientwise Schur
recursion and a two-sided base-multiplier interval bracket also close the
fixed-mass multiplier for this
authoritative projected source plus its structured `P122+` state tail. This
does not enclose an arbitrary continuum source ball.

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
(0.00299754007053101,
 0.529484348904136,
 0.248392465752816,
 6.81129754018804).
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
finite_l120_normalized_c4_upper=18.0818392701609
finite_l120_margin_factor=2421.336.
```

The same fixed-mass jet certifies the mass susceptibility lower bound

```text
chi_min=21.1365335461544.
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
(3.48629739677932e-7,
 6.90872394550816e-4,
 3.55015037333456e-1,
 1.28399552502936e1,
 3.52759038827179e2),
```

and its mass coefficients are

```text
(3.17717497656128e-6,
 6.35143160173226e-3,
 3.34814289173558,
 1.77787082779223e2,
 6.46478537594700e3).
```

After C4 normalization,

```text
p122_tail_normalized_c4_upper=3083.12645972897,
finite_plus_tail_normalized_c4_upper=3101.20829899914,
normalized_c4_target=43782.2095960076,
finite_plus_tail_margin_factor=14.1177906721511.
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

The marked state-tail construction gives absolute residual bounds; it does
not determine the sign of the true tail mass residual. Therefore the constant
multiplier correction is bracketed on both sides. After that base interval is
inserted into the finite generator, the finite fixed-mass jet is recomputed
over the whole interval and its residual balls are added to the shifted
structured-tail residual bounds. The complete order-zero through order-four
majorant is

```text
E_total <=
(0,
 0.133094478723440,
 25.7359869924851,
 188.289700643971,
 6752.78306150803).
```

Its fourth Cauchy-square coefficient is

```text
[E_total^2]_4 <= 712.461665589767.
```

If only the leading quadratic stationary correction were retained, its
normalized C4 budget would be

```text
24 [E_total^2]_4 / (2 chi_min M)
    = 147.304051378571.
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
|delta lambda_1| <= 0.00629694698967399,
|delta lambda_2| <= 1.21859792844837,
|delta lambda_3| <= 9.28092575889749,
|delta lambda_4| <= 357.714007237064,

normalized Schur C4 correction <= 148.314489351837,
source-specific fixed-mass total C4 <= 3249.52278835098.
```

Thus the directional order-one through order-four multiplier correction is
coefficientwise enclosed, including susceptibility variation and all
multiplier powers that can contribute through fourth order.

The projected finite path also returns an interval enclosure for its constant
multiplier after the Newton solve.  The source-cross comparison now charges
the full two-sided distance of that interval from the nominal source
multiplier.  It is not set to zero.  A regression with the interval
`1.0 +/- 0.2` verifies that the comparison diagonal is enlarged by strictly
more than `0.2`, including the negative Newton displacement that gives the
worst generator growth.

The true constant tail residual is only known to lie in
`[-3.1772e-6,3.1772e-6]`. Mass decreases monotonically with the multiplier.
The continuum spectral gap gives

```text
L3 <= 1743.16539962992,
M(-d)-M(0), M(0)-M(d) >= chi_min d - L3 d^2/2.
```

The two-sided bracket enclosing the unknown-sign correction is

```text
-1.50319940582753e-7
<= delta lambda_0 <=
 1.50319940582753e-7.
```

The comparison generator is charged by the worst negative shift before the
structured tail is recomputed. The finite fixed-mass direction jet is also
re-solved over the full base interval. Thus both signs of the constant
correction, and the finite residual coefficients created by that interval,
are retained. The scalar Schur convolution, division, base-shift bracket and
final C4 compositions are evaluated as complete Arb expressions rather than
ordinary binary64 arithmetic.

The checker records

```text
quadratic_legendre_correction_proved=1
directional_schur_at_shifted_base_enclosed=1
base_multiplier_shift_bracket_enclosed=1
two_sided_base_multiplier_bracket_enclosed=1
complete_shifted_mass_residual_jet_enclosed=1
structured_tail_base_multiplier_shift_transported=1
full_fixed_mass_multiplier_matched=1
full_p16_plus_multihigh_sector_enclosed=0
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
mass_susceptibility_lower=21.1365335461544
finite_l120_normalized_c4_upper=18.0818392701609
p122_tail_normalized_c4_upper=3083.12645972897
finite_plus_tail_normalized_c4_upper=3101.20829899914
finite_plus_tail_margin_factor=14.1177906721511
shifted_total_mass_residual_coefficient_uppers=
  (0.0, 0.133094478723440, 25.7359869924851,
   188.289700643971, 6752.78306150803)
schur_multiplier_displacement_coefficient_uppers=
  (0.0, 0.00629694698967399, 1.21859792844837,
   9.28092575889749, 357.714007237064)
schur_normalized_c4_correction_upper=148.314489351837
schur_candidate_total_normalized_c4_upper=3249.52278835098
directional_schur_at_shifted_base_enclosed=1
base_third_length_moment_global_upper=1743.16539962992
base_multiplier_shift_lower=-1.50319940582753e-7
base_multiplier_shift_upper=1.50319940582753e-7
base_multiplier_shift_bracket_enclosed=1
two_sided_base_multiplier_bracket_enclosed=1
complete_shifted_mass_residual_jet_enclosed=1
structured_tail_base_multiplier_shift_transported=1
full_fixed_mass_multiplier_matched=1
full_p2468_ball_enclosed=0
full_p16_plus_multihigh_sector_enclosed=0
continuum_source_enclosed=0
continuum_coercivity=0
elapsed_seconds=1323.26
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
- the structured `P122+` all-length angular-state tail over the two-sided
  base-multiplier interval;
- the finite-plus-tail shifted-multiplier C4 budget with factor `14.1178`
  margin;
- exact all-length raw moment jets `L0--L5`;
- the coefficientwise scalar Schur lemma and directional multiplier
  displacement through order four;
- a two-sided monotone interval bracket for the unknown-sign constant base
  multiplier shift;
- inclusion of the shifted finite residual balls in the complete Schur
  forcing through order four;
- interval transport of `L2--L5` over that bracket and closure of the
  fixed-mass multiplier for the authoritative projected source plus the
  structured `P122+` state tail.

Not established:

- transport of the matched continuum-tail result over the full `P2468` ball;
- closure of the full `P16+` multihigh source sector;
- the still-running all-cell C2 certificate;
- continuum source closure or continuum coercivity;
- global stability against disconnected or spatially modulated phases.

The next proof target is no longer the scalar mass multiplier. It is transport
of the matched C4 certificate over the `P2468` ball and, separately, closure
of the continuum source field beyond the current projected source.
