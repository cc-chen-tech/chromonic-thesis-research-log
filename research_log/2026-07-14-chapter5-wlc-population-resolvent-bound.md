# Chapter 5 Annealed WLC Population Reduced-Resolvent Theorem

## Result in one line

For every finite even-Legendre WLC generator with positive annealed tail gap,
the complete excited-state population operator is bounded by one spectral
quantity, `kappa_R`; this removes the earlier termwise ladder-summability
assumption at each finite modal endpoint, while leaving uniform control of
`kappa_R` in the singular rigid limit as an explicit open problem.

## Model and scope

The theorem belongs to the Chapter 5 axisymmetric annealed WLC-Onsager model:

- equilibrium aggregation with aggregate length summed exactly to infinity;
- homogeneous, apolar, axisymmetric orientation;
- a symmetric finite-modal WLC generator;
- second-virial Onsager exclusion;
- no salt, solvent, counterion, crowding, Maier-Saupe term, or fitted offset.

It is an exact finite-dimensional operator theorem plus binary64 endpoint
certification. It is not a proof of a uniform infinite-angular-basis or
`l_p -> infinity` theorem.

## Exact population operator

Let the symmetric generator have ascending eigenpairs `(gamma_i,v_i)`, with
dominant index `d`, and define

```text
p_i=<v_i|0>,
a_i=lambda_eff-gamma_i>0,
tau=a_d,
Delta_i=gamma_d-gamma_i,
g=Delta_(d-1),
epsilon=tau/g.
```

For aggregate minimum length one, introduce

```text
C(a)=1/(exp(a)-1),
M(a)=exp(a)/(exp(a)-1)^2,
D(a,b)=[C(a)-C(b)]/(b-a),
D(a,a)=M(a).
```

The exact normalized annealed segment-density matrix in the generator basis is

```text
W_ij=p_i p_j D(a_i,a_j)/Z,
Z=sum_i p_i^2 M(a_i),
tr W=1.
```

For transformed Gaunt matrices `G_k=v^T T_k v`, the complete population
coefficient is `c_k=tr(G_k W)`. The dominant-state approximation is generated
by `P_d=|d><d|`, so `c_d,k=tr(G_k P_d)`.

## Reduced-resolvent constant

On the excited subspace `Q=I-P_d`, define

```text
R_d=Q(gamma_d I-A)^(-1)Q,

kappa_R
 =g^2 ||R_d Q|0>||_2^2/p_d^2
 =(g^2/p_d^2) sum_(i<d) p_i^2/Delta_i^2.
```

The ideal radial harmonic ladder has equal relative projection weights and
`Delta_n=n g`, hence

```text
kappa_R=sum_(n>=1) n^-2=pi^2/6=1.64493406685... .
```

This harmonic value is a reference limit, not a fitted number and not a
numerical gate.

## Three scalar inequalities

For positive arguments,

```text
D(tau,tau+Delta)/M(tau)
 <=[1-exp(-tau)]/Delta
 <=tau/Delta,                                      (1)

D(a,b)<=1/(a b),                                   (2)

1/M(tau)=4 sinh^2(tau/2)<=exp(tau)tau^2.           (3)
```

For (1), discard the positive `C(tau+Delta)` term in the divided difference
and use `C(tau)/M(tau)=1-exp(-tau)`. For (2), `D(a,b)` is the interval average
of `M(s)` and `M(s)<=s^-2`; the average of `s^-2` over `[a,b]` is `1/(ab)`.
Equation (3) follows directly from `2 sinh(tau/2)<=exp(tau/2)tau`.

## Block theorem

Use the Frobenius-orthogonal decomposition

```text
W-P_d=X_cross+X_Q+delta_d P_d,

X_cross=P_d W Q+Q W P_d,
X_Q=Q W Q,
delta_d=W_dd-1.
```

Since `Z>=p_d^2 M(tau)`, inequality (1) gives

```text
||X_cross||_F^2
 =2 sum_(i<d) W_di^2
 <=2 epsilon^2 kappa_R.
```

The factor two is exact: both symmetric dominant-excited matrix entries occur
in the Frobenius norm. Inequalities (2)-(3) give

```text
||X_Q||_F<=exp(tau)epsilon^2 kappa_R.               (4)
```

Normalization gives `delta_d=-tr(X_Q)`. Applying the same diagonal estimate
directly gives

```text
|delta_d|=tr(X_Q)
 <=[p_d^2 M(tau)]^-1 sum_(i<d) p_i^2/a_i^2
 <=exp(tau)epsilon^2 kappa_R.                       (5)
```

The three matrix supports are Frobenius-orthogonal, therefore

```text
||W-P_d||_F
 <=sqrt[2 epsilon^2 kappa_R
         +2 exp(2tau)epsilon^4 kappa_R^2].          (6)
```

Equations (4)-(6) are exact finite-modal bounds. If `kappa_R` remains uniformly
bounded and `epsilon -> 0`, the complete excited population operator is first
order in `epsilon`, and both non-cross blocks are second order.

## Observable propagation

Flatten the transformed Gaunt matrices into

```text
B:X -> (tr(G_k X))_k.
```

Then

```text
||c-c_d||_2<=||B||_(F->2)||W-P_d||_F.               (7)
```

The implementation computes the exact coefficient remainder independently and
checks (7). The all-mode norm `||B||_(F->2)` can grow with angular cutoff, so
this step closes population summability but does not by itself prove uniform
full-ODF convergence.

## Authoritative nine-endpoint certificates

The full checker reuses the exact rigid-refinement schedule and each final
endpoint's own propagator, spectral population, and `lambda_eff`. All source,
trace, population-reconstruction, remainder-reconstruction, direct block, and
propagated coefficient gates close.

| `l_p` | `L` | `tau` | `g` | `epsilon` | `p_d^2` | `kappa_R` | `/ (pi^2/6)` | `||W-P_d||_F` | bound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 0.370017 | 1.158360 | 0.319432 | 0.299370 | 1.925322 | 1.170456 | 0.441682 | 0.744777 |
| 20 | 24 | 0.293397 | 1.037230 | 0.282865 | 0.177023 | 2.399449 | 1.458690 | 0.462531 | 0.718703 |
| 30 | 28 | 0.246766 | 0.972165 | 0.253831 | 0.127764 | 2.584150 | 1.570975 | 0.448566 | 0.651010 |
| 50 | 40 | 0.194384 | 0.895649 | 0.217032 | 0.084171 | 2.785028 | 1.693094 | 0.417536 | 0.559587 |
| 70 | 42 | 0.165030 | 0.846949 | 0.194852 | 0.063892 | 2.905585 | 1.766384 | 0.393464 | 0.504473 |
| 100 | 44 | 0.138356 | 0.796590 | 0.173685 | 0.047726 | 3.026693 | 1.840009 | 0.367052 | 0.452324 |
| 150 | 56 | 0.113053 | 0.741109 | 0.152545 | 0.034296 | 3.158333 | 1.920036 | 0.337363 | 0.400666 |
| 200 | 58 | 0.097926 | 0.703123 | 0.139273 | 0.027151 | 3.249106 | 1.975220 | 0.317011 | 0.368385 |
| 300 | 62 | 0.080080 | 0.652028 | 0.122817 | 0.019585 | 3.381832 | 2.055907 | 0.290232 | 0.328834 |

The largest trace defect is `2.22e-16`; the largest population and remainder
coefficient reconstruction defects are `1.83e-15` and `1.22e-15`. These are
binary64 consistency checks, not directed-rounding interval certificates.

The all-mode coefficient bound is deliberately loose because it uses one
global map norm. Its role is rigorous finite-modal propagation, not a sharp
estimate of the observed remainder.

## What has and has not been removed

The earlier boundary-layer derivation assumed a termwise dominated excited
ladder. At every finite endpoint, that assumption is now replaced by the exact
single certificate `kappa_R<infinity` and equations (1)-(7).

To pass from finite endpoints to a uniform singular-limit theorem still
requires

```text
sup_(l_p sufficiently large) kappa_R(l_p,L(l_p))<infinity
```

along a boundary-layer-resolving modal schedule. The observed values increase
from `1.9253` to `3.3818`; they neither approach `pi^2/6` in the tested window
nor show divergence. Therefore:

- finite-endpoint population summability is closed;
- convergence to the ideal harmonic constant is not established;
- uniform `l_p -> infinity` control is open;
- uniform full-ODF convergence is additionally limited by the observable map.

## Reproduction

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_population_resolvent.py --mode smoke
PYTHONPATH=src:. python scripts/check_chapter5_wlc_population_resolvent.py --mode full
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 python -m pytest -q \
  tests/test_chapter5_wlc_population_resolvent.py \
  tests/test_chapter5_wlc_population_remainder.py \
  tests/test_chapter5_wlc_population_boundary_layer.py
```

Recorded evidence:

```text
broader WLC regression set: 363 passed
post-review focused and adjacent tests: 219 passed
full endpoints: 9/9 closed
kappa_R range: 1.92532243042 -> 3.38183221578
uniform_kappa_control=OPEN/NOT PROVED
```

## Independent review

The read-only review checked the three scalar inequalities, normalization,
the cross-block factor `sqrt(2)`, Frobenius orthogonality, the definition of
`kappa_R`, the harmonic reference `pi^2/6`, Gaunt-map propagation, endpoint
provenance, and the claim boundary.

The review found no mathematical Critical issue. Its Important software
findings were fixed before closure:

- the aggregate refinement status now enters the source gate;
- every final endpoint's own root, tail, crossing, and modal flags enter the
  gate;
- the evidence rechecker recomputes derived bounds and returned-array
  diagnostics rather than trusting stored values;
- finite array entries whose norms overflow now fail closed.

The final re-review reported no remaining Critical or Important finding and
approved the theorem package. Binary64 budgets remain explicitly classified as
non-interval numerical evidence.

## Uniform-limit audit and next lemma

The finite theorem identifies the exact missing singular-limit input. With

```text
lambda_i=Delta_i/g,
nu=sum_(i<d) (p_i^2/p_d^2) delta_(lambda_i),
```

one has

```text
kappa_R=integral lambda^-2 dnu(lambda).
```

A top-two gap bound alone is insufficient. Parseval only gives

```text
kappa_R<=(1-p_d^2)/p_d^2,
```

and the strong-alignment scaling `p_d^2~alpha^-1` makes this crude estimate
diverge. What is missing is a uniform weighted spectral-measure tail bound, or
an equivalent heat-kernel/resolvent estimate, for the normalized constant
source.

The smallest clean next theorem is therefore a harmonic-Galerkin baseline:

1. prove or disprove `sup kappa_R^harm<infinity` when
   `L/sqrt(alpha)>=C>0`;
2. determine whether `kappa_R^harm -> pi^2/6` requires the stronger path
   `L/sqrt(alpha)->infinity`;
3. determine the path-dependent limit when `L/sqrt(alpha)->C`;
4. only then compare the real rescaled self-consistent WLC generator with that
   baseline by a form or norm-resolvent estimate.

This separates angular-cutoff effects from the harder question of whether the
full rescaled Onsager field is globally harmonic. The current repository has
now certified the finite harmonic-Galerkin paths: `C=2` is under-resolved,
while `C=4,6` give nearly identical terminal results compatible with harmonic
recovery. A uniform Galerkin theorem and transfer to the nonlinear WLC
generator remain open.

## Claim boundary

This result may claim:

- an exact finite-modal population reduced-resolvent theorem;
- one `kappa_R` certificate replacing termwise ladder control;
- first-order cross and second-order non-cross operator bounds;
- nine independently sourced endpoint certificates;
- a clean separation between population summability and observable topology.

It may not claim:

- a proof that `kappa_R` is uniformly bounded as `l_p -> infinity`;
- convergence of `kappa_R` to `pi^2/6`;
- a sharp all-mode coefficient bound;
- uniform nonlinear-binodal or full-ODF convergence;
- Chapter 6 or material-specific closure.
