# Chapter 5 degree-resolved continuum-tail design

## Scope

This package continues the baseline Chapter 5 Gate 6 calculation at

```text
beta=1, J=0, d=1, U=0, l_p=10.
```

The certified inputs are:

- the continuum axisymmetric stationary-source rectangle from S24;
- the exact-source full-sphere response through degree 12 from S28;
- the retained nonrotational separation
  `gamma >= 0.377207476410873`;
- the PR #21 result that a single degree-independent block-comparison
  constant cannot close the omitted angular tail.

The new target is a rigorous degree-resolved upper bound for the complete
full-sphere response above degree 12.  The calculation retains signed
spherical-harmonic order and WLC rotational damping instead of replacing
every omitted mode by the same worst-case insertion.

This package is not allowed to claim continuum coercivity merely because a
finite shell sum is small.  The remote infinite tail and the continuum
rotational Goldstone quotient are separate mandatory premises.

## Why the previous route failed

PR #21 proved a useful no-go, not a physical instability.  Its uniform
comparison erased the factor

```text
l(l+1)/(2 l_p)
```

which suppresses high angular degrees in the WLC generator.  The resulting
normalized grand-response upper bound was about `317.9`, even though direct
finite Arb diagnostics give shell traces of about

```text
l=14: 7.43e-3
l=16: 4.42e-3.
```

Those two numbers are route-selection diagnostics only.  They were evaluated
outside a production checker and do not yet include a certified transfer over
the full stationary-source rectangle.  They must not be quoted as theorem
data.

## Mathematical decomposition

Let `B(h)` denote the fixed-mass response at stationary source `h`, in
interaction-energy coordinates.  It is a positive covariance Schur
complement.  Let `P_l` project onto the complete real harmonic shell of even
degree `l`, including every signed order `m`.

For a finite shell,

```text
T_l(h) = trace(P_l B(h) P_l)
       = sum_(m=-l)^l <Y_lm, B(h) Y_lm>.
```

Positivity implies

```text
||P_E B(h) P_E|| <= trace(P_E B(h) P_E)
```

for every finite direct sum `E` of high shells.  Therefore a certified upper
bound on every diagonal response is sufficient; a complete high-block
matrix is not required.

Choose even cutoffs

```text
L_low = 12 < L_explicit < L_remote.
```

The continuum high-tail budget is split into

```text
delta_high
 = sum_(even l=14)^L_explicit sup_(h in source rectangle) T_l(h)
 + delta_remote.
```

The nonrotational high-tail gate can close only if

```text
delta_high < gamma.
```

### Explicit finite shells

For each even `l` and each signed order `m`:

1. build the real full-sphere harmonic basis with exact selection rules;
2. construct the WLC generator at the certified axisymmetric source;
3. evaluate the aggregate-length response with Arb;
4. impose the fixed-mass Schur complement before extracting the diagonal
   response;
5. sum outward-rounded upper endpoints over every signed order.

The checker must prove its quadrature and retained-basis sizes are sufficient
for all products it evaluates.  A user-supplied larger cutoff with an
underresolved quadrature must raise an error; it must not silently return a
smaller shell trace.

The existing finite-atlas implementation may be reused, but the production
interface must expose:

- requested and actually represented maximum degree;
- polar and azimuthal quadrature orders;
- exact shell and signed-order inventory;
- Arb precision and aggregate-length spectral margin;
- source-cache and evaluator signatures;
- maximum interval radius and every response ball.

### Transfer over the certified source rectangle

The finite-shell center response is not enough.  The source belongs to the
S24 rectangle

```text
||u_low||  <= 0.001195,
||u_high|| <= 0.001695.
```

The shell certificate must enclose

```text
sup_(h in rectangle) T_l(h).
```

The preferred transfer is an exact mixed source-response Taylor enclosure:

- retained low-source insertions are evaluated with the already certified
  low tensor directions;
- high-source insertions use the complete S24 high-response envelope;
- the Taylor remainder is charged with outward arithmetic and the declared
  source radii.

If the needed mixed response tensors are unavailable for a shell, the shell
status is `source_transfer_open`.  The checker must not replace this premise
by the binary64 center or by an empirical finite-difference slope.

### Remote infinite tail

The remote tail must retain WLC degree damping.  On degrees `l >= K`, the
rotational part of the generator has quadratic-form bound

```text
<g, -D_rot g> >= K(K+1)/(2 l_p) ||g||^2.
```

The certified stationary field supplies a multiplication-potential bound

```text
||V_h|| <= V_infinity.
```

Thus, when the directed gap

```text
eta_K = K(K+1)/(2 l_p) - V_infinity - spectral_shift
```

is positive, a resolvent or semigroup Neumann estimate can bound the
aggregate-length response in the remote sector.  The production proof must:

- state the exact Hilbert norm and generator sign convention;
- include the annealed all-length geometric resolvent;
- distinguish grand response from fixed-mass response and use only the
  proved order `0 <= B_fixed <= B_grand`;
- include coupling paths that leave and re-enter the remote sector;
- combine the exact Onsager coefficient decay and shell degeneracy;
- provide a monotone summable envelope and an analytic first-omitted
  remainder.

The existing axisymmetric stationary-source tail may provide
`V_infinity`.  Pointwise occupation/Harnack bounds may supply auxiliary
normalizability inputs, but they do not by themselves prove the
sign-changing response inequality

```text
B <= C (-Delta)^(-1).
```

The implementation must fail closed unless that operator-order bridge or the
alternative resolvent bound is explicitly proved.

### Low-high coupling

For positive `B`, writing `B=XX*` gives

```text
||B|| <= ||B_LL|| + ||B_HH||.
```

This is the only low-high combination used here.  It avoids an unproved
entrywise comparison of signed full-sphere blocks.  Once
`||B_HH|| <= delta_high` is certified, every retained nonrotational block has

```text
I-B >= (gamma-delta_high) I.
```

This conclusion remains conditional on the exact-source separation transfer
and the identification of the rotational subspace.

## Rotational Goldstone quotient

Rotational invariance gives exact zero modes in the signed-order `m=+-1`
sectors.  For an axisymmetric source

```text
h = sum_l h_l Y_l0,
```

the infinitesimal rotation has harmonic coefficients proportional to

```text
sqrt(l(l+1)/2) h_l.
```

The continuum quotient needs a separate certificate containing:

- the analytic rotation-tangent formula and normalization;
- a rigorous norm bound for the tangent tail above the finite cutoff;
- an angle bound between the finite tangent and the exact continuum tangent;
- removal of exactly the two rotational directions and no additional mode;
- a positive lower bound on the orthogonal complement.

The degree-resolved response-tail package may report the nonrotational
high-tail result before this quotient closes, but it must keep
`continuum_goldstone_quotient=false` and `continuum_coercivity=false`.

## Alternatives considered

### Uniform block comparison

This is now a certified no-go at the baseline.  It remains useful as a
cross-check but is not a candidate closure route.

### Occupation/Harnack promoted directly to response order

This would be shorter, but the available occupation theorem controls a
positive marginal rather than every sign-changing perturbation.  Without an
operator-order proof, using it as the response bound is invalid.

### Direct very-large finite atlas

Increasing the finite cutoff makes the observed trace small, but no finite
cutoff proves the continuum result.  It is used only for the explicit band
and for validating the remote analytic envelope.

### Selected route

Use signed-order, degree-resolved Arb shells for the finite band, then a WLC
generator/resolvent bound for the infinite remote tail.  Treat source
transfer and the Goldstone quotient as explicit, independently testable
premises.

## Interfaces

### Finite-shell enclosure

```text
Chapter5WLCDegreeShellResponse
evaluate_chapter5_wlc_degree_shell_response(...)
```

The result stores each signed-order ball, their directed trace upper bound,
the source-transfer charge, quadrature sufficiency, and provenance.

### Remote-tail enclosure

```text
Chapter5WLCRemoteResponseTail
evaluate_chapter5_wlc_remote_response_tail(...)
```

The result stores the generator gap, potential bound, all-length resolvent
factor, shell envelope, analytic remainder, and every theorem premise.

### Combined certificate

```text
Chapter5WLCDegreeResolvedTailCertificate
certify_chapter5_wlc_degree_resolved_tail(...)
```

It combines explicit shell trace uppers and the remote bound against the
retained separation.  It carries independent booleans for:

```text
finite_shells_enclosed
source_rectangle_transferred
remote_tail_enclosed
nonrotational_high_tail_enclosed
goldstone_quotient_enclosed
continuum_coercivity
```

No later flag may be true when a prerequisite is false.

### Production checker

```text
scripts/check_chapter5_wlc_degree_resolved_tail.py
```

The checker reconstructs or verifies every prerequisite signature, evaluates
the declared shell inventory, evaluates the remote tail, and prints a
machine-readable ledger.  Evidence values and generated metadata must come
from the same parsed objects; no independent hard-coded copy is permitted.

## Fail-closed rules

The production path returns nonzero or raises `ValueError` for:

- odd, unordered, missing, or duplicated shell degrees;
- missing or duplicated signed orders within a shell;
- insufficient polar/azimuthal quadrature;
- requested degree different from represented degree;
- nonfinite or nondecaying aggregate-length spectrum;
- open Arb balls or an interval radius above its declared ceiling;
- source/evaluator signature mismatch;
- center-only data presented as source-rectangle data;
- nonpositive remote generator gap;
- a nonsummable or nonmonotone remote shell envelope;
- an inflated retained separation or deflated tail upper bound;
- promotion of Goldstone quotient or coercivity without their certificates.

## Test strategy

All implementation begins with failing tests.

1. Synthetic positive semidefinite blocks verify trace domination and outward
   shell summation.
2. Signed-order inventory tests cover missing, duplicated, and permuted
   evidence.
3. Quadrature tests reproduce the degree-16 underresolution failure and
   require an explicit sufficient configuration.
4. Small finite generators compare Arb diagonal responses with direct
   aggregate-length sums.
5. Source-transfer tests include a synthetic response whose maximum is away
   from the rectangle center.
6. Remote-tail tests cover a positive gap, zero gap, nonsummable envelope,
   and an intentionally omitted re-entry coupling.
7. Adversarial checker fixtures cover duplicated/conflicting markers and
   provenance mismatches.
8. The authoritative checker runs under `PYTHONWARNINGS=error`.
9. Existing S24, S28, PR #21 checkers, Chapter 5 tests, paper builder, and
   eventually the full suite remain green.

## Milestones and acceptable outcomes

The work is divided into evidence-preserving milestones.

1. Productionize the finite degree-14 and degree-16 shell enclosures with
   quadrature/provenance checks.
2. Add certified transfer across the S24 source rectangle.
3. Derive and implement the remote WLC resolvent envelope.
4. Extend explicit shells until the combined high-tail bound either closes
   below `gamma` or a precisely defined route no-go is proved.
5. Certify the continuum rotational tangent and quotient.

For each milestone, a rigorous negative result is publishable progress.
However, a route no-go does not complete Gate 6; the next mathematically
distinct route must then be pursued.

## Claim boundary

Even a successful degree-resolved tail certificate would establish only a
baseline, continuum-angular, local nonrotational stability statement.

It would not by itself prove:

- the continuum rotational Goldstone quotient;
- finite-wavevector stability;
- stability for every persistence length on the binodal;
- absence of disconnected nematic branches;
- absence of first-order smectic, columnar, biaxial, or other phases;
- quantitative agreement with a chromonic material.

Those claims remain separate gates and must remain false in metadata until
their own checkers close.
