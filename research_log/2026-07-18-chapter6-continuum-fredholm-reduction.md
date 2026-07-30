# Chapter 6 continuum Fredholm reduction

## Question

The finite full-sphere calculations through degree 20 show a positive physical
generalized spectrum after removing the two rotational zero modes.  That fact
alone does not prove continuum stability: a negative direction could remain
outside every tested Galerkin space.  The useful continuum question is
therefore not whether another finite matrix is positive, but whether the full
angular Hessian has a structure that confines any unresolved instability to a
discrete, quantitatively controllable set of modes.

This note proves that structure at fixed finite persistence length and fixed
molecular density.  It also states exactly what is still needed for an
unconditional coercivity theorem.

## Fixed-density response operator

Let `X_0` be the closed nonconstant apolar tangent subspace of
`L^2(S^2)`; the fixed-density/activity reduction removes the constant mode.
Let `h` be an angular field perturbation at a stationary ordered phase of
molecular density `M>0`.  Write

```text
S = -D_h m |_M,
```

where the derivative is taken at fixed molecular density after eliminating the
activity.  The preceding WLC terminal theorem establishes, for every fixed
finite persistence length, that `S` is positive, self-adjoint, and compact.

The angular part of the unified Onsager/Maier-Saupe interaction is

```text
W = 2 d M K - (u M/5) P_2.                            (1)
```

Here `K` is the self-adjoint Onsager convolution, `P_2` is the orthogonal
projector onto the five degree-two real spherical harmonics, `d` is the
excluded-volume angular scale, and `u` is the Maier-Saupe strength.  Thus `W`
is bounded and self-adjoint.

With the Euler residual written as `R(h)=h-Wm(h)`, variation at fixed density
gives `D_h m=-S` and hence

```text
D_h R = I + W S.
```

The molecular response pairs a field perturbation with `M S`.  The symmetric
fixed-density Hessian form is consequently

```text
H = M S (I + W S)
  = M (S + S W S).                                    (2)
```

Equation (2), rather than the unsymmetrized residual Jacobian, is the object
whose sign determines local angular stability.

### Strict-response lemma

The response completion used below is infinite-dimensional.  At finite
persistence length the WLC orientational process is an elliptic diffusion on
the sphere.  Its heat kernel is strictly positive for every positive contour
interval, and weighting by a finite stationary angular field preserves this
full path-space support.  For any nonzero `h` in `X_0`, the additive path
observable

```text
A_h = integral h(u(s)) ds
```

is not almost surely constant: an elliptic diffusion additive functional can
have zero variance only when its integrand is constant almost everywhere, and
the constant direction has been removed from `X_0`.  Hence every fixed-length
WLC component has `Var(A_h)>0`.

Eliminating the scalar activity at fixed molecular density takes the Schur
complement of the joint covariance of `A_h` and molecular count `N`.  Equality
in that Schur complement would require `A_h=aN+b` almost surely.  Conditional
on any chain length of positive annealed weight, `N` is fixed while `A_h` has
positive variance, so equality is impossible.  Therefore

```text
<h,S h> > 0  for every nonzero h in X_0.               (3)
```

Thus `ker(S)={0}` on `X_0`; in particular `S` has infinite rank because
`X_0` is infinite-dimensional.  The quotient notation below is retained so
the construction also states correctly for a more general semidefinite
response, but the finite-persistence WLC considered here has a genuinely
infinite-dimensional response completion.

## Response-normalized Fredholm theorem

On `X_0/ker(S)`, equip field perturbations with the response norm

```text
||h||_S^2 = <h,S h>
```

and complete this quotient to the response Hilbert space `H_S`.  The map
`U[h]=S^(1/2)h` is an isometry from the quotient into
`closure(ran S^(1/2))=(ker S)^perp` and extends to the completion.  On this
image, the quadratic form (2) is represented by the bounded operator

```text
G = M [I + C],
C = S^(1/2) W S^(1/2).                                (4)
```

Thus (4) is a bounded extension on the response completion; no boundedness of
`S^(-1/2)` on the original `L^2` space is assumed.  Because `S^(1/2)` is
compact and `W` is bounded, `C` is compact.  It is also self-adjoint.  Weyl's
theorem and the spectral theorem for compact self-adjoint operators therefore
give:

1. the essential spectrum of `G` is the singleton `{M}`;
2. every generalized eigenvalue different from `M` is isolated and has finite
   multiplicity;
3. generalized eigenvalues can accumulate only at `M`;
4. quotienting the known two-dimensional rotational subspace contained in the
   kernel is a finite-dimensional modification and leaves the essential
   spectrum unchanged;
5. any negative physical spectrum consists of finitely many discrete modes.

The essential spectrum is nonempty because the strict-response lemma makes
the completed response space infinite-dimensional.  The fifth statement
follows because the compact eigenvalues of `C` can
accumulate only at zero.  Eigenvalues of `G` are `M(1+c_j)`; infinitely many
negative values would require infinitely many `c_j<-1`, which is impossible
for a compact operator.

This also resolves the apparent conflict with the raw field Hessian.  Equation
(2) is compact, so its raw eigenvalues may accumulate at zero.  A closing raw
gap is compatible with a positive response-normalized essential spectrum
anchored at `M`.

## Exact finite Galerkin identity

For a full-sphere Galerkin cutoff `L`, the executable certificate constructs

```text
S_L       = susceptibility_metric,
W_L       = diag(2 d M kappa_l - (u M/5) 1_(l=2)),
C_L       = S_L^(1/2) W_L S_L^(1/2),
G_L^pred  = M (I + C_L).                              (5)
```

It compares (5) against the independently finite-differenced generalized
Hessian; it does not overwrite the observed matrix.  For each whitened
rotational tangent `q_rot`, rotational invariance also requires

```text
C_L q_rot = -q_rot.                                   (6)
```

The fresh authoritative refinement produced:

| L | M | minimum physical curvature | curvature / M | min C_L | max C_L | operator reconstruction error | Goldstone residual |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.26104368911 | 1.33313378078 | 0.589609916517 | -0.999999964464 | -3.37643265317e-3 | 8.13308191461e-8 | 3.55566399436e-8 |
| 8 | 2.72735157671 | 1.86573974699 | 0.684084796008 | -0.999999975780 | -6.36283914274e-5 | 2.90755679255e-7 | 2.43074395379e-8 |
| 12 | 2.74598432547 | 1.87575029657 | 0.683088493688 | -0.999999976406 | -9.56437429561e-6 | 2.98021423307e-7 | 2.36788486488e-8 |

All finite rows close.  The eigenvalues near `-1` are the two rotational
Goldstone directions of `C_L`; they become zero directions of `G_L` and are
removed before reporting the physical minimum.  The finite physical ratio is
positive at every tested cutoff and is nearly unchanged between `L=8` and
`L=12`.  This is numerical evidence, not the missing continuum tail bound.

## Conditional coercivity certificate

Let `Q` be the quotient by the two known rotational Goldstone directions.
Augment the finite physical
Galerkin operator by the essential anchor `M I` on its orthogonal complement,
and let its minimum be `min(M,mu_L)`.  Suppose an independent argument proves

```text
||G_phys/M - G_L,aug/M|| <= epsilon_L,                (7)
```

where `epsilon_L` includes both the compact-operator Galerkin tail and the
error in the finite rotational quotient.  The min-max principle then gives

```text
lambda_min(G_phys)
  >= M [min(1,mu_L/M) - epsilon_L].                   (8)
```

Thus the continuum physical Hessian is coercive whenever

```text
epsilon_L < min(1,mu_L/M).                            (9)
```

The software implements (8) only when nonnegative tail and quotient bounds
are supplied explicitly.  It does not infer `epsilon_L` from successive
cutoffs, a fitted decay law, or the terminal harmonic sequence.

## Claim boundary

Established analytically:

- at fixed finite persistence length, the complete response-normalized
  continuum Hessian is `M` times identity plus compact self-adjoint;
- its essential spectrum is `{M}` even after quotienting rotations;
- any physical instability is a finite-multiplicity discrete mode;
- equations (7)--(9) give a rigorous sufficient finite-plus-tail criterion for
  full continuum coercivity.

Established computationally:

- the exact Galerkin factorization and Goldstone identity close for
  `L=4,8,12`;
- the complete finite physical generalized spectrum is positive at those
  cutoffs.

Still open:

- an explicit operator-norm bound for the Galerkin tail and rotational
  quotient error at the production WLC binodal;
- unconditional complete continuum coercivity;
- uniform control of the joint high-degree and rigid-chain limit;
- disconnected biaxial branches and spatially modulated instabilities.

The correct current conclusion is therefore stronger than finite-cutoff
positivity but weaker than unconditional stability: high angular modes cannot
form a hidden unstable continuum band, while a finite set of discrete modes
must still be excluded by a quantitative tail certificate.

## Reproduction

```bash
PYTHONPATH=src python scripts/check_chapter6_continuum_fredholm.py --mode smoke
PYTHONPATH=src python scripts/check_chapter6_continuum_fredholm.py --mode full
python -m pytest -q tests/test_chapter6_continuum_fredholm.py
```

The production checker deliberately prints
`continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED` until the independent bound
required by (7) is available.

On the current macOS Accelerate-backed NumPy runtime, finite matrix products
emit known spurious `divide/overflow/invalid encountered in matmul` warnings.
The checker separately requires every source array and diagnostic to be finite,
and the reconstruction and spectral gates above close.  These warnings are a
runtime reproducibility debt to remove with a warning-clean BLAS environment;
they are not suppressed or treated as evidence for continuum coercivity.
