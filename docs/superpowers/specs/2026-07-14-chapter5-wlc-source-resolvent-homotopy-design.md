# Chapter 5 WLC Source-Resolvent Homotopy Design

## Objective

Explain the certified finite-endpoint separation between the nonlinear WLC and
matched harmonic source-resolvent vectors without adding a fitted parameter or
replacing the self-consistent field by an uncontrolled local Taylor model.

The target is an exact finite-modal response identity plus quadrature-certified
endpoint evidence. A uniform rigid-limit theorem remains outside this stage.

## Route selection

Three routes were compared.

### Route A: polar Taylor truncation

Expand the self-consistent field as

```text
W(theta)=W_min+k theta^2/2+q theta^4/24+...
```

For Legendre coefficients `w_l`, the exact derivatives are

```text
k=-1/2 sum_l w_l sqrt(2l+1) l(l+1),
q= 1/8 sum_l w_l sqrt(2l+1) l(l+1)[3l(l+1)-2].
```

This route is rejected for the current theorem. The `q` weight grows as `l^4`
and amplifies the terminal modes. Paired-cutoff diagnostics are stable through
`l_p=100` but lose derivative convergence at `l_p=150,200,300`; the quartic
coefficient changes sign and order of magnitude. The global quadratic-plus-
quartic generator also increases the source-vector error. A Taylor coefficient
cannot be promoted when the underlying modal derivative is not converged.

### Route B: empirical endpoint regression

Fit `kappa_R` or the vector gap against `l_p` and infer a limiting exponent.

This route is rejected because the current finite window does not establish an
asymptotic regime for the excited spectral measure. It would restate the trend
without identifying its operator mechanism.

### Route C: exact full-matrix homotopy

Use the complete self-consistent finite-modal generator and connect it to the
matched harmonic generator by a parameter-free affine path. This route is
selected because it preserves every resolved angular mode and admits an exact
source-weighted response decomposition.

## Matched path and invariance

At one authoritative endpoint, let `H` be the spherical harmonic-Galerkin
generator at the existing variational `alpha_var`, source degree `L`, and source
quadrature. Let `A_WLC` be the endpoint propagator generator and define

```text
A_1=l_p A_WLC,
D=A_1-H,
A_s=H+sD,  0<=s<=1.                              (1)
```

The source-resolvent vector is invariant under `A -> cA+bI` for `c>0`.
Therefore `u(A_1)=u(A_WLC)`, and scalar gauge choices do not affect the path
observable.

For every sampled `s`, require a simple dominant and subdominant eigenvalue and
a nonzero dominant constant-source projection. The exploratory 21-point scan
found a positive scaled dominant gap at every endpoint and no source-projection
zero. These observations motivate the path but are not substituted for the
production certificate.

## Exact differential identity

Let `lambda` and `v` be the dominant eigenpair of `A_s`, oriented so
`p=<e_0,v>>0`. Let `mu` and `w` be the subdominant eigenpair,

```text
g=lambda-mu,
Q=I-vv^T,
R=Q(lambda I-A_s)^(-1)Q,
z=R e_0,
u=g z/p.                                           (2)
```

For the path derivative `dot A=D`, standard symmetric eigenpair perturbation
gives

```text
dot lambda = v^T D v,
dot v      = R D v,
dot p      = e_0^T dot v,
dot g      = dot lambda-w^T D w.                   (3)
```

Differentiating the constrained reduced-resolvent equation gives

```text
dot z
 =R[(D-dot lambda I)z-p dot v]
  -v(dot v^T z).                                   (4)
```

Hence

```text
dot u
 = (dot g/g)u              [gap normalization]
   -(dot p/p)u              [dominant-source overlap]
   +(g/p)dot z.             [excited resolvent deformation]  (5)
```

Equation (5) is exact in every certified finite basis. Integrating it gives

```text
u_WLC-u_harm
 =I_gap+I_overlap+I_deformation.                   (6)
```

This decomposition identifies which operator channel produces the observed
source-resolvent separation.

## Numerical certificate

Use fixed Gauss-Legendre orders `24` and `48` on `s in [0,1]`. The upper-order
integrals are the reported values. The lower/upper component differences and
the reconstruction defect in equation (6) are separate gates.

At every quadrature node, recompute:

- eigensystem ordering, orthogonality, and eigenpair residual;
- dominant and subdominant simplicity;
- positive constant-source projection after sign orientation;
- `u=gz/p` against the existing direct eigenpair source vector;
- equation (4) and equation (5);
- all three response components and finite arithmetic budgets.

At each endpoint report:

```text
lp L alpha_var vector_gap
projection_gap projection_overlap projection_deformation
norm_gap norm_overlap norm_deformation
reconstruction_relative_defect quadrature_relative_difference
minimum_scaled_gap minimum_source_projection_squared.
```

The projection of one integrated component `I_j` onto the endpoint difference
`Delta u` is

```text
projection_j=<I_j,Delta u>/||Delta u||^2.          (7)
```

No monotonicity, fitted exponent, or limiting value is a closure condition.

## Software boundaries

Create:

- `src/chromonic/chapter5_wlc_source_resolvent_homotopy.py` for the exact local
  response and integrated path certificate;
- `tests/test_chapter5_wlc_source_resolvent_homotopy.py` for analytic finite-
  difference checks, affine invariance, path reconstruction, malformed spectra,
  and returned-diagnostic tampering;
- `scripts/check_chapter5_wlc_source_resolvent_homotopy.py` for truthful smoke and
  authoritative nine-endpoint evidence;
- `research_log/2026-07-14-chapter5-wlc-source-resolvent-homotopy.md` for the
  theorem, endpoint decomposition, and claim boundary.

Modify:

- `research_log/2026-07-14-chapter5-wlc-nonlinear-harmonic-resolvent.md`;
- `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`.

Reuse the authoritative refinement, rigid asymptote, variational harmonic trial,
population-resolvent certificate, harmonic-Galerkin certificate, and paired
source-resolvent certificate. Do not duplicate those solvers.

## Validation and claim levels

May claim after closure:

- the exact finite-modal response identity (5);
- the exact path decomposition (6), up to independently refined numerical
  quadrature;
- the measured finite-branch contribution of gap, overlap, and excited-
  resolvent deformation channels;
- if all nine certified values retain the exploratory signs, that the finite-
  branch separation is driven by excited-resolvent deformation while gap and
  overlap normalization oppose it.

May not claim:

- convergence of the homotopy decomposition as `L,l_p -> infinity`;
- an asymptotic nonzero gap or divergence of `kappa_R(WLC)`;
- a converged quartic Taylor coefficient at the high-rigidity endpoints;
- Chapter 6 arbitrary-orientation or material-specific closure.

## Next theorem after this stage

The finite decomposition will identify the correct channel. The remaining
analytic target is then a uniform source-weighted bound on the deformation term

```text
integral_0^1 (g_s/p_s) dot z_s ds
```

along a specified growing Galerkin path. That is narrower and better posed than
full operator-norm convergence of the nonlinear WLC generator.
