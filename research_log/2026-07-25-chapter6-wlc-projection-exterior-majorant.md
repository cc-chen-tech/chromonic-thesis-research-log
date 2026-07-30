# Chapter 6 WLC: marked projection-exterior majorant

## Result

The finite P10 correlated tensor still omits paths that leave the angular
projection.  A new positive comparison theorem now bounds such paths without
splitting the all-length response into unrelated principal and transverse
charges.

For a projection `P` and its exterior `Q`, suppose the base generator has

```text
sup spec(PAP) <= a,
sup spec(QAQ) <= d,
||QAP|| <= c.
```

Introduce three comparison states:

```text
P0 = projected paths that have not visited Q,
Q  = paths currently in the exterior block,
P1 = projected paths that have already visited Q.
```

The Metzler comparison generator is

```text
       input:  P0   Q   P1
output:
P0             a   0    0
Q              c   d    c
P1             0   c    a.                           (1)
```

Every common or high insertion is lifted by the same state rule, replacing
each operator block by its operator-norm upper bound.  Positivity of the
Dyson series then implies that the `(P1,P0)` entry contains every path that
starts and ends in the projected sector and visits `Q` at least once.

The existing exact correlated identity

```text
R (D_h exp A) R,      R=(I-exp A)^(-1),
```

is evaluated directly on this marked comparison system with Arb.  Common
derivatives through order three remain correlated inside the two resolvents.
The result is therefore a pathwise projection-exterior majorant, rather than
the previously excluded sum of independent principal, multiplier, and
transverse absolute bounds.

## Cubic reconstruction

For each of the 20 anchored P2468 cubic directions, the marked response gives
an absolute directional error bound.  The exact rational cubic reconstruction
is then applied with absolute inverse coefficients.  This avoids representing
a symmetric error interval as `abs([-u,u])`, which python-flint does not
evaluate as a finite nonnegative ball.

The fixed-high-slot cubic Frobenius result is multiplied by two when embedded
in the complete symmetric fourth tensor:

```text
||T_one-high||_F = 2 ||T(h,.,.,.)||_F.
```

## Validation

A two-dimensional signed matrix example was evaluated in three ways:

1. the complete correlated response;
2. its one-dimensional projected response;
3. the marked projection-exterior majorant.

The marked result contains the absolute difference between the first two.
The remote python-flint suite reports:

```text
10 passed
```

for the projection-exterior, correlated-response, and cubic reconstruction
tests.

## Current L120 diagnostic

Using the current source-adjacent constants, the `L=120` split has strong
rotational diffusion:

```text
projected spectral upper       = -0.199941992450403
exterior spectral upper        = -751.50
base cross-norm upper          = 0.93
marked comparison gap lower    = 0.198790789724512
```

The finite P10 direction has approximate block norms

```text
PP = 0.263970,
PQ = QP = 0.094868,
QQ = 0.251086.
```

Using the transported common multiplier bounds and direction-resolved P2468
block norms gives the conservative marked result

```text
maximum directional exterior upper = 1212.89392386505
fixed-slot cubic Frobenius upper    = 6820.99700319704
embedded fourth Frobenius upper     = 13641.9940063941
current mixed fourth target         = 2701.73608171408.
```

The theorem closes, but this two-block specialization does not fit the tensor
budget.  This is not evidence of a physical divergence: collapsing every
degree through P120 into one projected norm erases the fact that P8/P10 can
reach the exterior only from a thin high-degree boundary layer.

## Next reduction

The next comparison must retain the buffer split

```text
P_low    : L <= 60,
P_buffer : 62 <= L <= 120,
Q_tail   : L > 120.
```

The known source has bandwidth 60 and the perturbations have bandwidth at
most 10.  Consequently there is no direct perturbative jump from genuinely
low harmonics into `Q_tail`; every tail path must first occupy the
diffusion-damped buffer.  A marked three-block system can preserve this
selection rule while retaining the same all-length correlated Arb kernel.

## Buffer result

The marked theorem has now been generalized from two blocks to an arbitrary
finite shell decomposition followed by one marked tail block.  Arb encloses
the largest eigenvalue of the symmetric block-comparison matrix before the
all-length resolvent is evaluated.

For the three-block split above, using the P60-truncated source generator,
direction-resolved P2468 block norms, and the transported multiplier bounds
gives

```text
maximum directional exterior upper = 0.00296341379719509
fixed-slot cubic Frobenius upper    = 0.0166059832440937
embedded fourth Frobenius upper     = 0.0332119664881874.
```

The improvement from `13641.99` to `0.03322` is the quantitative selection
rule that the two-block compression erased.  A tail path must enter the
`P62--P120` buffer before it can reach degrees above P120, and that buffer is
strongly diffusion damped.

This is not yet the continuum certificate.  The displayed result uses the
source generator truncated at P60 and binary64 diagnostic block norms.  The
authoritative checker must:

1. enclose every rectangular block norm outward with Arb;
2. replace the finite P122--P180 tail block by the infinite diffusion bound;
3. add the structured coupling caused by the stationary source field above
   P60.

The existing scalar `L-infinity` source-tail bound must not be inserted into
every block independently.  Doing so destroys the selection rule.  The
source-tail coupling must instead use its Legendre coefficient decay and
Gaunt bandwidth.

## Structured stationary-source tail

The third input has now been reduced to a finite explicit calculation plus an
analytic remainder.  Positivity of the orientation density gives

```text
|h_l| <= 2 a rho |kappa_l| sqrt(2l+1).
```

Modes P62 through P240 are inserted explicitly with absolute coefficient
bounds and Gaunt matrices.  The shell selection rules imply:

```text
l > 120 cannot act inside low-low,
l > 180 cannot connect low-buffer,
l > 240 cannot act inside buffer-buffer.
```

Only blocks involving the infinite tail receive the residual P242-and-higher
`L-infinity` allowance.  The resulting source-tail block majorant is

```text
[[0.00721265, 0.01271191, 0.02282172],
 [0.01271191, 0.01154940, 0.03036279],
 [0.02282172, 0.03036279, 0.06251809]].
```

Here the explicit terminal remainder is

```text
||h_(l>240)||_infinity <= 0.0159205327224125,
```

whereas the complete P62-and-higher scalar tail is
`0.0625180907656837`.  The structured matrix prevents the latter number from
being charged to low-low and low-buffer blocks where Gaunt selection makes
it impossible.

The new buffer checker now combines:

1. the closed source-adjacent P2468 cell;
2. Arb spectral and rectangular Frobenius block bounds;
3. the infinite P122 diffusion block;
4. this structured stationary-source tail;
5. the marked correlated all-length tensor reconstruction.

The original full authoritative run closes the subset of paths that visit the
infinite P122-and-higher tail:

```text
spectral gap lower                    = 0.199941992450430
buffer spectral upper                 = -196.498238099992
infinite-tail spectral upper          = -749.619501112790
maximum directional exterior upper    = 62.5027285052295
embedded exterior Frobenius upper     = 516.076697192882
mixed fourth target                   = 2701.73608171408
exterior-only margin factor           = 5.23514449772631
elapsed time                          = 121.792042 s.
```

The finite source-adjacent P10 response independently closes at
`8.71032855313857`.  Their outward-rounded arithmetic sum is

```text
candidate P10 sum    = 524.787025746021
candidate margin     = 5.14825243225740.
```

This candidate is not a certificate.  The signed finite cell ends at P60,
whereas the marked result above records only paths that visit P122 and higher.
Paths that enter P62--P120 and return to P60 without visiting P122 were omitted.

The identical P122-and-higher marked-shell construction was evaluated for P12.
The authoritative 128-bit Arb run gives

```text
spectral gap lower                    = 0.199941992450430
buffer spectral upper                 = -196.498238099992
infinite-tail spectral upper          = -749.619501112790
maximum directional exterior upper    = 48.3881648143187
embedded exterior Frobenius upper     = 399.534980007842
mixed fourth target                   = 2701.73608171408
exterior-only margin factor           = 6.76220160162459
elapsed time                          = 122.090996 s.
```

The arithmetic sum with the L60 finite P12 response `3.13318174834171` is

```text
candidate P12 sum = 402.668161756184
candidate margin  = 6.70958456196491.
```

It has the same P62--P120 gap and is not a certificate.

The P14 checker gives a third independently enclosed point:

```text
maximum directional exterior upper    = 38.8777769729194
embedded exterior Frobenius upper     = 321.009174341040
exterior-only margin factor           = 8.41638276307879
elapsed time                          = 122.474474 s.
```

Together with the L60 finite P14 response `1.23390303268436`, the arithmetic
ledger is

```text
candidate P14 sum = 322.243077373724
candidate margin  = 8.38415553790382.
```

This also has the P62--P120 gap.  The numerical decrease across P10, P12, and
P14 remains evidence for diffusion damping, but none of the three candidate
sums is a matched projection certificate.

## P60-departure audit

The marked comparison has now been generalized to mark the first transition
out of P60, rather than only a visit to the final P122+ block.  A three-block
signed test verifies that it contains paths which enter the buffer and return
without ever reaching the final tail.

Applied to P10, the complete absolute departure majorant is rigorous but far
too loose:

```text
maximum directional P60-departure upper = 266468.678115718
embedded fourth Frobenius upper          = 2201297.12464458
mixed fourth target                      = 2701.73608171408
target margin factor                     = 0.00122733821412241
every P60-departure path enclosed        = 1
budget positive                          = 0.
```

The next constructive route is therefore a signed L120 source-adjacent
projection paired with the already enclosed P122+ tail.  The complete absolute
P60-departure majorant is an exclusion result, not a physical divergence.

## Claim boundary

Established:

- a marked block-semigroup comparison for paths that cross an angular cutoff;
- its arbitrary-shell extension with an Arb-enclosed comparison spectrum;
- a P62--P240 explicit stationary-source tail with a Gaunt-localized
  P242-and-higher remainder;
- direct all-length and fixed-mass correlated evaluation of that comparison;
- exact cubic reconstruction from directional magnitude bounds;
- a finite signed-matrix validation of the projection-exterior inequality.

Not established:

```text
P10 P122+ marked tail enclosed                  = 1
P12 P122+ marked tail enclosed                  = 1
P14 P122+ marked tail enclosed                  = 1
complete P10 P60-departure paths enclosed       = 1
complete P10 P60-departure budget positive      = 0
matched L120 plus P122+ P10 certificate         = 0
matched L120 plus P122+ P12 certificate         = 0
matched L120 plus P122+ P14 certificate         = 0
P16-and-higher sectors summed                   = 0
full P2468 ball enclosed                        = 0
continuum source enclosed                     = 0
continuum coercivity                           = 0
```

The displayed WLC constants are a source-adjacent diagnostic.  The current
two-block majorant is intentionally recorded as insufficient; it must not be
added to the finite P10 result as if it were a completed continuum tail
certificate.
