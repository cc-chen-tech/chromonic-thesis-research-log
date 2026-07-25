# Chapter 6 WLC: correlated all-length one-high identity

## Purpose

The dimension-free transverse theorem proves that an independent absolute
bound cannot fit the remaining fourth-response budget.  The correct next
step is to preserve the all-length and fixed-mass cancellations before taking
norms.

## Sum all lengths first

Let

```text
B = exp(G-lambda I)
R = (I-B)^(-1).
```

The annealed aggregate sum is

```text
sum_(n>=1) B^n = B R = R-I.                          (1)
```

For one high angular direction `h`, differentiation of the resolvent gives

```text
D_h R = R (D_h B) R,
```

and therefore

```text
D_h sum_(n>=1) B^n = R (D_h B) R.                   (2)
```

Equation (2) is exact.  It sums every chain length and retains the signed
principal/transverse cancellation inside the two resolvent factors.  It also
avoids the geometric-moment majorants that made the generic semigroup bound
too large.

## Eliminate high multiplier derivatives

Write the fixed-mass free energy along a field coordinate as

```text
F(f) = A(f,lambda(f)) + rho lambda(f),
```

where stationarity is

```text
A_lambda = -rho.
```

The envelope theorem gives

```text
D_h F = A_h.                                         (3)
```

Applying three common derivatives `f` to (3) yields

```text
D_f^3 D_h F =
    A_hfff
  + 3 A_hfflambda lambda_f
  + 3 A_hflambdalambda lambda_f^2
  + A_hlambdalambdalambda lambda_f^3
  + 3 A_hflambda lambda_ff
  + 3 A_hlambdalambda lambda_f lambda_ff
  + A_hlambda lambda_fff.                            (4)
```

Only the pure-common derivatives

```text
lambda_f, lambda_ff, lambda_fff
```

occur.  No multiplier derivative containing `h` is required.

## Arb correlated kernel

The existing P2468 Arb cells already enclose the pure-common multiplier jet.
For each high direction, form the Fréchet derivative of the one-step
transfer:

```text
D_h exp(A)
```

as the upper-right block of

```text
exp([[A,H],
     [0,A]]).
```

This construction is now implemented as

```text
evaluate_chapter6_arb_correlated_one_high_jet.
```

It accepts the four Arb Taylor coefficient blocks of the already substituted
common path

```text
G(f)-lambda(f) I
```

and one Arb high-direction matrix.  It then:

1. builds the doubled matrix coefficients;
2. evaluates the block-Toeplitz exponential through common order three;
3. extracts the Taylor series of `B` and `D_h B`;
4. forms the Arb inverse series `R=(I-B)^(-1)`;
5. evaluates the order-three coefficient of `R(D_hB)R`;
6. multiplies by `3! z/rho`.

The commuting exact test gives

```text
D_h D_f^3 F/rho =
0.00993392651805793...
```

inside the returned Arb ball.  The kernel certifies the infinite finite-modal
length sum whenever the supplied spectral-gap lower bound is positive.

This is the required low-level interface for a P10/P12 base-cell enclosure
and later diffusion-localized P14-and-higher control.

## Verification

```bash
PYTHONPATH=src:. python3 -m pytest -q \
  tests/test_chapter6_wlc_correlated_response.py \
  tests/test_chapter6_wlc_arb_correlated_response.py
```

The non-Arb tests compare (2) with a direct finite difference and verify (4)
coefficient by coefficient.  The remote `python-flint` suite reports
`5 passed`, including the exact commuting Arb enclosure.

## Claim boundary

Established:

- the exact all-length one-high resolvent identity;
- the exact third-order fixed-mass envelope identity;
- zero dependence on high-direction multiplier derivatives.
- an Arb block-Toeplitz enclosure of the correlated one-high response.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

Wiring the Arb kernel to the P2468 base-cell coefficient blocks and
reconstructing the one-high trilinear tensor are the next implementation
gates.

## Authoritative Chapter 5 P2/P10 bridge

The kernel is now connected to the cached authoritative `L=400`,
`l_p=10` Chapter 5 source.  The common direction is the energy-whitened
`P2` mode.  Its multiplier coefficients through cubic order come from the
closed fixed-mass Arb jet.  The high direction is the first mode outside the
`P2,P4,P6,P8` low block, namely energy-whitened `P10`.

The production command is

```bash
PYTHONPATH=src:. PYTHONWARNINGS=error .venv/bin/python \
  scripts/check_chapter5_wlc_arb_p2_p10_correlated_l400.py --mode full
```

On the cached source with residual `3.18e-12`, 128-bit Arb arithmetic and
length cutoff 180, it reports

```text
normalized_one_high_interval=
[-0.00620853295555,-0.00614534556365]
fixed_mass_common_path_certified=true
one_high_response_certified=true
uniform_high_tensor_certified=false
continuum_source_enclosed=false
continuum_coercivity=false
```

The sign is resolved and the absolute upper bound is
`0.00620853295555`.  The run took about 16 minutes on the local Accelerate
machine.  The source cache avoids repeating the preceding `L=400`
continuation, while the fixed-mass and doubled-block Arb jets are recomputed.

This closes one real low/high tensor entry, not the angular truncation
theorem.  The still-missing objects are:

1. the complete symmetric cubic low-direction dependence for one high leg;
2. a uniform bound over `P10,P12,...`;
3. terms containing two, three, or four high legs;
4. the outward fifth-response bound on the working field ball.

Consequently this result is evidence that the first tested high coupling is
small, but it is not a substitute for the uniform tensor norm required by
the continuum source certificate.

## Exact 20-direction reconstruction gate

For a fixed high direction, the remaining response is a homogeneous cubic
polynomial of the four low energy coordinates `(P2,P4,P6,P8)`.  It has

```text
binomial(4+3-1,3) = 20
```

independent monomial coefficients.  The implementation now supplies 20
integer directions whose evaluation matrix has an exact rational inverse.
There is therefore no sampling assumption: once all 20 direction intervals
are available, interval multiplication by the rational inverse encloses every
cubic coefficient.

`bound_chapter5_wlc_one_high_cubic_unit_sphere` then applies the sharp
monomial estimate

```text
max_(||x||_2=1) |x^alpha|
  = product_i (alpha_i/3)^(alpha_i/2)
```

and directed rounding to produce a reproducible, conservative unit-sphere
bound.  The durable production runner is

```bash
PYTHONPATH=src:. PYTHONWARNINGS=error .venv/bin/python \
  scripts/run_chapter5_wlc_one_high_p10_directions_l400.py \
  --max-new-directions 1
```

It checkpoints every completed direction atomically.  The uniform one-high
low-sphere flag remains false until all 20 Arb direction intervals close.

The first runner checkpoint closes direction `(1,0,0,0)` in `912.941 s`:

```text
completed=1/20
lower=-0.00620853295555
upper=-0.00614534556365
jet_closed=true
one_high_low_sphere_bound_certified=false
```

This independently reproduces the dedicated `P2^3 P10` checker interval in
the common four-coordinate runner.

The first four coordinate axes are now closed:

| Common direction | Arb lower | Arb upper | elapsed (s) |
|---|---:|---:|---:|
| `P2` | `-0.00620853295555` | `-0.00614534556365` | `912.941` |
| `P4` | `-0.00313702463609` | `-0.00313139092213` | `902.669` |
| `P6` | `4.79524480834e-06` | `6.06455919172e-06` | `904.021` |
| `P8` | `0.000159340123218` | `0.000159932391853` | `913.123` |

Thus the checkpoint is `4/20`.  The signs of the pure responses already
change between the lower and higher low modes, so the mixed coefficients
cannot be inferred from the axes.  The remaining 16 exact-design directions
are still required before the unit-sphere bound can be evaluated.

The first signed pair then closes:

```text
Q(P2+P4) in [-0.0391804586835,-0.0390023322396]
Q(P2-P4) in [ 0.0043548835601, 0.00441676947599]
```

where `Q(v)=D_(P10)D_v^3 F`.  Exact interval combinations with the two pure
axes give the monomial-coefficient enclosures

```text
[P2^2 P4] Q in [-0.0186672231576,-0.0185415832638]
[P2 P4^2] Q in [-0.0112674419981,-0.0110842484263].
```

Equivalently, the symmetric tensor entries after division by the
multinomial factor three are

```text
T(P2,P2,P4;P10) in [-0.00622240771921,-0.00618052775459]
T(P2,P4,P4;P10) in [-0.00375581399935,-0.00369474947542].
```

These cross entries are comparable to or larger than the corresponding pure
axes, so an axis-only bound would be invalid.  The checkpoint is now `6/20`;
the other five signed pairs and four three-mode directions remain open.
