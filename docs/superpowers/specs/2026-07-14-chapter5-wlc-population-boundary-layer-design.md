# Chapter 5 WLC Population Boundary-Layer Split Design

## Objective

Resolve the apparent contradiction in the annealed WLC rigid continuation:
the scalar population kernels and every fixed smooth mode decrease, while the
unweighted norm over all boundary-layer-resolving Legendre modes increases.

The target is a theorem-style asymptotic statement that distinguishes three
topologies:

```text
absolute L2 over the shrinking angular layer,
relative L2 compared with the dominant ODF,
fixed smooth observables and negative Sobolev norms.
```

This stage must determine whether the existing growth is a cutoff artifact or
the expected signature of a nonuniform rigid/angular limit. It must not add a
new physical interaction or fit endpoint powers.

## Approaches considered

### A. Force an absolute-L2 convergence bound

This is contradicted by the modal-converged continuation:

```text
||f_annealed-f_dominant||_2: 0.7514 -> 1.4005.
```

The dominant ODF itself becomes a delta-like boundary layer, so its L2 norm
diverges. Absolute L2 is therefore not a scale-invariant measure of shape
agreement. This route is rejected.

### B. Use only endpoint effective powers

Relative L2, fixed modes, and negative Sobolev norms can be computed from the
existing nine endpoints. This diagnoses the split but does not explain it and
would turn another finite scan into the main result. It is retained only as
validation evidence.

### C. Derive the universal harmonic population boundary layer

Use the radial two-dimensional harmonic eigenbasis, the exact annealed length
resolvent, and the already derived small parameter `epsilon=tau/g`. Sum the
leading dominant/excited ladder analytically, derive norm and moment powers,
then evaluate those no-fit predictions on the authoritative continuation.

This route is selected. An operator/resolvent statement records the conditions
under which the harmonic profile is the leading term; endpoint data validate
but do not define the profile.

## Asymptotic setting

In the polar boundary layer let

```text
x=alpha theta^2,
alpha=A_alpha l_p^(4/5),
tau=A_tau l_p^(-1/2),
g=A_g l_p^(-1/5),
epsilon=tau/g=(A_tau/A_g) l_p^(-3/10).
```

Here `tau=lambda_eff-gamma_0` is the positive annealed tail gap and `g` is the
top-two even-sector WLC spacing. The required joint limit is

```text
alpha -> infinity,
g -> 0,
epsilon -> 0,
L/sqrt(alpha) bounded away from zero.
```

The last condition resolves the shrinking angular layer instead of taking a
fixed modal projection.

The leading radial oscillator amplitudes are

```text
psi_n(theta)
 =sqrt(2 alpha) exp(-x/2) L_n(x),

gamma_n=gamma_0-n g,

p_n=<1|psi_n>
 =sqrt(2/alpha)(-1)^n.
```

The Laguerre normalization uses

```text
dmu=theta dtheta=dx/(2 alpha),
integral_0^infinity exp(-x)L_n(x)L_m(x)dx=delta_nm.
```

## Resolvent expansion

For minimum aggregate length one, the exact population kernels are built from

```text
C(a)=1/(exp(a)-1),
M(a)=-dC(a)/da,
D(a,b)=[C(a)-C(b)]/(b-a).
```

The dominant exponent is `-tau` and the `n`th excited exponent is
`-(tau+n g)`. For every fixed `n>=1`, the joint limit gives

```text
D(tau,tau+n g)/M(tau)
 =epsilon/n+o(epsilon),

M(tau+n g)/M(tau)
 =epsilon^2/n^2+o(epsilon^2).
```

Since `sum n^-2` converges, the dominant molecular normalization differs from
the full normalization only by `O(epsilon^2)`. The dominant/excited cross block
is `O(epsilon)`; excited diagonal and excited/excited blocks are `O(epsilon^2)`
under a dominated harmonic-ladder remainder assumption.

The exact finite-modal identity from
`chapter5_wlc_population_remainder.py` remains authoritative away from this
asymptotic limit. The new theorem is conditional on harmonic spectral/profile
convergence and dominated summability; it is not a uniform nonlinear-binodal
error proof.

## Universal leading profile

The leading cross correction is

```text
delta f(theta)
 =2 epsilon sum_(n>=1) (-1)^n psi_0(theta)psi_n(theta)/n
  +O(epsilon^2 alpha).
```

Define

```text
S(x)=sum_(n>=1) (-1)^n L_n(x)/n.
```

Integrating the Laguerre generating function gives the closed form

```text
S(x)=Ei(x/2)-EulerGamma-ln x,
S(0)=-ln 2.
```

Therefore

```text
delta f(theta)=alpha epsilon R(x)+O(epsilon^2 alpha),

R(x)=4 exp(-x)[Ei(x/2)-EulerGamma-ln x].
```

The profile is negative at the pole and positive in its shoulder. It is the
universal broadening produced by finite chain ends. Its exact moment identities
are

```text
(1/2) integral_0^infinity R(x)dx=0,

(1/2) integral_0^infinity x R(x)dx=2.
```

The first preserves `P0=1`; the second fixes every smooth low-order moment.

## Norm-splitting theorem

The dominant density is

```text
f_0(theta)=2 alpha exp(-x),
||f_0||_2=sqrt(alpha).
```

Define the universal relative-L2 amplitude

```text
C_BL
 =[(1/2) integral_0^infinity R(x)^2 dx]^(1/2)
 =1.05595863720... .
```

Then the leading cross block obeys

```text
||delta f||_2
 ~ C_BL epsilon sqrt(alpha),

||delta f||_2/||f_0||_2
 ~ C_BL epsilon.
```

Along the Chapter 5 rigid binodal this yields the no-fit powers

```text
absolute L2       l_p^( 1/10),
relative L2       l_p^(-3/10).
```

There is no contradiction: the correction becomes a decreasing fraction of a
distribution whose absolute L2 norm diverges faster.

For the normalized coefficient of any fixed even Legendre degree `ell>0`,

```text
delta c_ell
 ~-sqrt(2 ell+1) ell(ell+1) epsilon/(2 alpha),
```

so

```text
delta c_ell=O(l_p^(-11/10)).
```

For the coefficient-space `H^{-s}` norm with weight

```text
[1+ell(ell+1)]^(-s),
```

boundary-layer scaling, including the fixed low modes outside the active
`ell~sqrt(alpha)` band, gives the piecewise law

```text
||delta f||_(H^-s)
 = O(epsilon alpha^((1-s)/2)),        0<=s<3,
 = O(epsilon alpha^(-1)sqrt(log alpha)), s=3,
 = O(epsilon alpha^(-1)),            s>3.

l_p power = 1/10-(2/5)s,             0<=s<3,
          = -11/10 with sqrt(log alpha), s=3,
          = -11/10,                  s>3.
```

Thus the correction converges for every `s>1/4`, while unweighted absolute L2
need not converge. This topology threshold is a conditional harmonic
boundary-layer result, not an endpoint-fitted exponent.

## Absolute-L2 cutoff-path nonuniformity

Let `P_L` project onto fixed even Legendre degrees through `L`. The fixed-mode
law gives

```text
lim_(l_p->infinity) ||P_L delta f||_2=0
```

for every fixed `L`. Sending `L` to infinity afterward still gives zero.

Along a boundary-layer-resolving path `L~sqrt(alpha)`, however,

```text
||P_L delta f||_2~l_p^(1/10).
```

Hence fixed-cutoff and boundary-layer-resolving paths are nonuniform and
path-dependent in absolute L2. This result alone does not prove that both full
iterated limits exist and differ; noncommutation follows only conditionally if
those iterated limits exist. Relative L2 and `H^{-s}`, `s>1/4`, retain
convergence. The theorem does not say the physical ODF diverges; it says
absolute L2 is singular for a shrinking normalized peak.

## Software components

### `src/chromonic/chapter5_wlc_population_boundary_layer.py`

Owns:

- stable evaluation of `S(x)` and `R(x)` on nonnegative finite inputs;
- deterministic quadrature of the mass, second moment, and `C_BL`;
- the conditional powers and amplitudes obtained from
  `Chapter5WLCRigidBinodalAsymptote`;
- endpoint diagnostics consuming an existing population remainder and a
  dominant-shape result without modifying the phase solver.

The endpoint diagnostic reports:

```text
epsilon=tau/g,
R01,
absolute and relative total remainder,
relative cross/diagonal/excited-cross blocks,
H^-1/2 and H^-1 norms,
fixed P2/P4/P6 coefficients,
measured cross-relative/(C_BL R01).
```

All returned arrays are read-only. Nonfinite inputs, unresolved gaps, mismatched
degrees, nonclosed source diagnostics, or failed universal quadrature identities
fail closed.

### `tests/test_chapter5_wlc_population_boundary_layer.py`

Tests independently verify:

- Laguerre sums against the closed profile;
- `P0` and second-moment identities;
- the universal L2 amplitude against a separate quadrature;
- the `1/10`, `-3/10`, `-11/10`, and piecewise `H^{-s}` powers, including the
  `s=3` logarithmic correction;
- endpoint norms against direct NumPy calculations;
- sign-invariance and source/dimension failure paths;
- injected smoke/full checker provenance and nonzero failure exits.

### `scripts/check_chapter5_wlc_population_boundary_layer.py`

Smoke mode evaluates a small real WLC source and states
`full_continuation=SKIPPED/NOT RUN`.

Full mode reuses the exact authoritative rigid-refinement schedule and each
final endpoint's own propagator/population. It also evaluates the no-fit
variational dominant shape at that endpoint. It prints all nine rows and
requires:

- exact schedule and endpoint count;
- closed root, tail, physical-crossing, modal, source-status, population, and
  dominant-shape gates;
- final absolute L2 larger than the initial value;
- final relative L2, `H^-1`, and fixed low modes smaller in magnitude than the
  initial values;
- final cross-profile ratio within `0.10` of one;
- paired modal convergence inherited from the authoritative source.

Endpoint effective powers are printed only as numerical evidence. They cannot
replace the analytic powers.

## Claim boundary

This stage may claim:

- an exact universal leading profile for the radial harmonic population cross
  block;
- conditional norm and fixed-observable powers under the stated harmonic and
  dominated-remainder assumptions;
- numerical validation on the authoritative exact-infinite-length continuation;
- absolute-L2 cutoff-path nonuniformity between fixed-modal and
  boundary-layer-resolving paths within that asymptotic theory; full
  noncommutation is only a conditional consequence if both iterated limits
  exist.

It may not claim:

- a uniform error theorem for the full nonlinear WLC binodal;
- directed certification of LAPACK eigenvectors or singular values;
- complete annealed ODF convergence in absolute L2;
- arbitrary three-dimensional orientation, Chapter 6 closure, or a material
  fit;
- that endpoint effective powers prove the asymptotic exponents.
