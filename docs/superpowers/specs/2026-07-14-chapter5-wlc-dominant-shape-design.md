# Chapter 5 WLC Dominant-Shape Spectral Bound Design

## Objective

Control the second unresolved term in the high-rigidity comparison

```text
||f_annealed-f_heat||
  <= ||f_annealed-f_dominant||
   + ||f_dominant-f_heat||.
```

The population-remainder stage decomposed the first term but did not prove it
vanishes along a growing modal cutoff. This stage addresses only the second
term: the shape difference between the dominant finite-modal WLC generator
eigenstate and the axisymmetric heat-kernel boundary layer.

The output must be an exact finite-dimensional spectral inequality, a
fail-closed binary64 evaluation, and evidence on the authoritative
exact-infinite rigid continuation. It must not turn finite endpoint evidence
into a uniform infinite-dimensional theorem.

## Model and basis

The WLC generator is the real symmetric matrix already stored in
`Chapter5WLCPropagatorState`:

```text
A = diag[-l(l+1)/(2 l_p)] - W,
```

in the orthonormal apolar half-range basis

```text
phi_l(mu)=sqrt(2l+1) P_l(mu),  l=0,2,...,L.
```

Let its eigenvalues be ordered

```text
lambda_0 <= ... <= lambda_1 < lambda_d,
```

where `lambda_d` is the dominant eigenvalue and `lambda_1` denotes the next
largest even-sector eigenvalue in this section only. The dominant amplitude
`v` has unit Euclidean norm. Its ODF is `v(mu)^2`, with normalized Legendre
coefficients

```text
c_k(v)=v^T T_k v.
```

Because an amplitude of degree `L` has a squared density through degree `2L`,
shape analysis must use all even output modes `0,2,...,2L`. Restricting the
output to the generator cutoff would hide exactly representable density modes.

## Approaches considered

### A. Match `S2` or fit a Gaussian width

This gives a compact shape diagnostic but is circular in the matched moment
and provides no bound on the remaining modes. It is retained only as a
possible validation statistic, not as the selected method.

### B. Use the modal field curvature directly

The harmonic prediction `alpha=sqrt(k l_p)` is analytic. In the current
continuation, however, `k` differentiates every field mode and is not stable
under the observable-converged modal pair at `l_p=200`: the final-pair
localization parameter jumps from about `63.6` to `124.5`. This is a useful
warning but not a stable shape certificate.

### C. Variational harmonic trial plus spectral residual

Project the normalized harmonic amplitude into the actual generator basis,
choose its width by maximizing the actual Rayleigh quotient, and use the true
top-two even-sector spectral separation to bound its angle from the dominant
eigenstate. Propagate that angle through the exact quadratic ODF map and add
the independently certified heat-kernel tail. This route is selected.

The variational parameter is determined by the operator, not by fitting the
dominant eigenvector, `S2`, or the endpoint table. Any normalized trial gives
a valid exact-arithmetic spectral inequality; imperfect optimization only
loosens the bound.

## Harmonic trial family

For `alpha>0`, define on `mu in [0,1]`

```text
g_alpha(mu)=exp[-alpha arccos(mu)^2/2].
```

Project it into the generator basis using the source quadrature and normalize
the coefficient vector:

```text
q_raw,l = integral_0^1 phi_l(mu) g_alpha(mu) dmu,
q(alpha)=q_raw/||q_raw||_2.
```

The quadrature projection is simply a deterministic construction of a finite
coefficient vector. The subsequent matrix inequalities apply to that vector;
they do not require the projection integral itself to be an interval
certificate.

Use the no-fit rigid-binodal prediction

```text
alpha_asym=A_alpha l_p^(4/5)
```

only to set the deterministic search bracket

```text
alpha in [alpha_asym/4,4 alpha_asym].
```

Maximize

```text
r(alpha)=q(alpha)^T A q(alpha)
```

in `log(alpha)` by a fixed-iteration golden-section search. Report the final
bracket, width, endpoint margin, and whether the maximizer is interior. A
boundary maximizer is unresolved rather than silently accepted.

No SciPy dependency is introduced.

## Exact spectral angle bounds

For the selected unit trial `q`, define

```text
r=q^T A q,
e=Aq-rq,
epsilon=||e||_2,
Delta=lambda_d-lambda_1,
delta_r=r-lambda_1.
```

Require `Delta>0` and `delta_r>0`. Expanding `q` in the exact eigenbasis gives
two independent exact-arithmetic bounds on the principal angle `theta` to the
dominant state:

```text
sin(theta) <= epsilon/delta_r,                    (1)

sin(theta)^2
  <= (lambda_d-r)/(lambda_d-lambda_1).            (2)
```

Equation (1) is the residual/separation bound. Equation (2) follows from

```text
lambda_d-r
 =sum_(i<d)|a_i|^2(lambda_d-lambda_i)
 >=Delta sin(theta)^2.
```

When the exact dominant eigenvalue is available and `r>lambda_1`, the
Rayleigh-defect bound is at least as sharp. Indeed the Temple variance
identity implies

```text
epsilon^2 >= (lambda_d-r)(r-lambda_1),
```

so equation (1) cannot improve equation (2) in exact arithmetic. The
diagnostic therefore uses equation (2) for ODF propagation and reports
equation (1) as an independent residual audit. After binary64 allowances it
also requires the two bounds to respect this ordering up to their numerical
budget. The actual eigenvector overlap may be reported as a validation
measurement, but it never determines the bound or the variational width.

## ODF propagation through the tangent map

Build an analysis basis through degree `2L` with enough Gauss-Legendre points
to integrate every polynomial product `phi_k phi_i phi_j` for
`k<=2L`, `i,j<=L`. Let

```text
B(X)_k=tr(T_k X),
C_q(w)_k=q^T T_k w,
P_q=I-qq^T.
```

Use the Euclidean coefficient norm, equal to the half-range `L2` norm for the
represented density. Compute

```text
||B||_(F->2),
||C_q P_q||_(2->2).
```

Write the sign-aligned dominant vector as

```text
v=a q+w,
w perpendicular to q,
||w||=sin(theta),
a^2=1-||w||^2.
```

Then

```text
c(v)-c(q)
 =-||w||^2 c(q)+2a C_q(w)+B(ww^T),
```

and therefore

```text
||c(v)-c(q)||_2
 <= 2 ||C_q P_q|| sin(theta)
    +[||c(q)||_2+||B||] sin(theta)^2.              (3)
```

This tangent-map bound is strictly sharper than treating
`vv^T-qq^T` as an arbitrary matrix. The implementation also reports the
coarser global-map bound for audit purposes:

```text
||c(v)-c(q)||_2 <= sqrt(2)||B|| sin(theta).         (4)
```

## Heat-kernel comparison and tail

At the variational width, the target heat-kernel ODF moments are

```text
S_l=exp[-l(l+1)/(4 alpha)],
c_l^heat=sqrt(2l+1) S_l.
```

Let `h` contain these normalized coefficients through degree `2L`, and let
`c(q)` be the trial-density coefficients through the same degree. The
represented mismatch is computed directly:

```text
E_trial=||c(q)-h||_2.
```

Reuse `evaluate_chapter5_wlc_modal_squared_l2_fraction` at cutoff `2L` and
the same `alpha`. If its certified upper relative omitted squared-L2 fraction
is `eta_tail`, then the relative heat-tail norm is at most

```text
sqrt(eta_tail).
```

Since the complete heat norm is no smaller than `||h||_2`, equations (3) and
the triangle inequality give the conservative relative shape bound

```text
E_shape
 <= [E_ODF_bound+E_trial]/||h||_2
    +sqrt(eta_tail).                                (5)
```

The direct finite-modal comparison using the known dominant eigenvector is
also reported for validation:

```text
E_direct
 =sqrt(||c(v)-h||_2^2+heat_tail^2)/||f_heat||_2.
```

Only equation (5) is the a posteriori spectral upper bound. `E_direct` is
numerical evidence and must not be substituted into the certificate.

## Binary64 closure semantics

The analytic spectral and ODF inequalities are exact. Their implementation is
a fail-closed binary64 evaluation, not a directed-rounding proof.

Report independent allowances for:

1. trial normalization and `T0=I` closure;
2. Rayleigh/residual/gap arithmetic;
3. SVD operator-norm evaluation;
4. ODF coefficient reconstruction and triangle evaluation.

Use scale-aware forms with coefficient `256 eps` and explicit dimension
factors. Inflate numerator-like quantities and deflate positive denominators
when evaluating angle bounds. Reject nonfinite values, unresolved spectral
separation, noninterior variational optima, failed heat-tail convergence, a
bound below the directly measured error beyond its allowance, or any `P0`
normalization failure.

Do not call these allowances interval certificates. The only directed
certificate consumed here is the existing Decimal heat-tail fraction.

## Authoritative continuation evidence

The checker reuses

```text
CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
```

and must preserve the source root, tail, physical-crossing, modal-convergence,
and source-status gates as independent columns. It must pass each final
endpoint's own propagator and effective multiplier through unchanged.

For each of the nine final endpoints, print:

- `l_p`, generator cutoff `L`, analysis cutoff `2L`;
- asymptotic and variational localization parameters and their ratio;
- Rayleigh quotient, residual, top-two gap, both angle bounds, and selected
  angle bound;
- tangent and global ODF map norms;
- represented trial/heat mismatch and certified heat-tail relative norm;
- tangent-map relative shape bound and direct validation error;
- source and local status fields.

Smoke mode must state `full_continuation=SKIPPED/NOT RUN` and make no endpoint
claim. Full mode must fail nonzero if the returned schedule is not the exact
authoritative schedule or any endpoint is unresolved.

The prototype values establish feasible but not final gates:

```text
variational alpha:          6.57 -> 105.25,
residual angle bound:       0.050 -> 0.033,
tangent relative bound:     0.155 -> 0.086,
direct relative error:      0.035 -> 0.016.
```

The final checker may require every tangent relative bound to be below `0.2`
and every direct validation error to be below its evaluated bound. It must not
require a fitted power or monotonicity at every cutoff jump.

## Testing strategy

1. Synthetic diagonal generators verify equations (1) and (2), including a
   case where each is the sharper bound.
2. Real propagators verify trial normalization, interior variational search,
   Rayleigh stationarity, sign invariance, and actual angle below both bounds.
3. Analysis through `2L` verifies exact `P0`, zero density coefficients above
   `2L`, and agreement with direct quadrature.
4. Independent matrix constructions verify `B`, `C_q P_q`, equations (3)-(4),
   and the direct error lying below the reported bound.
5. Existing Decimal heat-tail tests remain authoritative; shape tests verify
   correct use of `sqrt(eta_tail)` rather than `eta_tail`.
6. Invalid shapes, nonfinite controls, unresolved dominant gaps, noninterior
   optima, failed tail certificates, and falsified source provenance fail
   loudly.
7. Checker fixtures cover truthful smoke output, exact nine-row output,
   source-gate precedence, endpoint-specific inputs, and nonzero failure exits.

## Claim boundary

Passing this stage establishes an exact finite-dimensional a posteriori
spectral inequality and a verified binary64 upper evaluation for the dominant
shape term at each checked endpoint. It can show that the current finite-modal
dominant WLC ODF lies within a quantitative relative `L2` neighborhood of a
heat-kernel boundary layer.

It does not establish:

- uniform convergence as `l_p -> infinity`;
- a limiting power for the shape error from nine finite endpoints;
- convergence of the annealed population term;
- stability propagation through the nonlinear binodal map;
- arbitrary non-axisymmetric orientation sectors;
- a material-specific chromonic prediction.

The next combined theorem must add the population term in a compatible norm
and then propagate the angular error through the coexistence equations.
