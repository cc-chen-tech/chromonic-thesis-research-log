# Chapter 5 Infinite-Length WLC Spectral Closure Design

## Objective

Remove the aggregate-length cutoff from the finite-modal annealed WLC theory.
Use the exact spectrum of the WLC generator to sum all integer chain lengths
`n >= 1`, then solve the unified Onsager-Maier-Saupe I-N binodal without
`Lmax`.

This stage does not add salt, solvent, counterions, crowding, or fitted
offsets. Its purpose is to decide whether the Chapter 5 annealed WLC binodal
exists when arbitrarily long aggregates are allowed.

## Alternatives considered

### Empirical cutoff extrapolation

Fit finite-`Lmax` endpoints to powers of `1/Lmax`. This is rejected because
the physical tail is exponential, its decay rate varies with the
self-consistent field, and a power fit has no controlled error.

### Tail diagnostic only

Compute omitted mass beyond `Lmax` while retaining the finite solver. This is
useful as a validation layer but does not remove the mass and field residuals
caused by truncation.

### Exact finite-modal spectral closure

This is the selected route. It sums the complete annealed distribution and
its orientational moments from the eigensystem already used by the WLC
propagator. The remaining approximation is angular modal truncation, which is
separate and explicitly refinable.

## Exact spectral population law

Let the symmetric finite-modal WLC generator be

```text
G v_j = gamma_j v_j,
c_j = <v_j|0>,
x_j = gamma_j-lambda_eff,
r_j = exp(x_j).
```

The single-chain partition factor is

```text
Q_n = sum_j c_j^2 exp(n gamma_j).
```

Annealed mass action therefore gives the exact finite-modal population

```text
rho_n = exp(-beta J) sum_j c_j^2 r_j^n.           (1)
```

Normalizability is equivalent to

```text
max_j x_j < 0.                                    (2)
```

For a lower length `m`, define

```text
h_m(x) = sum_(n=m)^infinity exp(nx)
       = exp(mx)/(1-exp(x)).                       (3)
```

Then the exact aggregate count, molecular mass, and second length moment are

```text
N_m = A sum_j c_j^2 h_m(x_j),
M_m = A sum_j c_j^2 h_m'(x_j),
K_m = A sum_j c_j^2 h_m''(x_j),                   (4)
A = exp(-beta J).
```

For `m=Lmax+1`, these are exact omitted-tail moments. For `m=1`, they are the
complete infinite-length moments.

## Exact orientational moments

Let `T_k` be multiplication by the normalized Legendre mode and
`T_k^eig=V^T T_k V`. Differentiating the aggregate generating function gives

```text
M_(m,k)
 = A sum_ij c_i c_j h_m[x_i,x_j] T_(k,ij)^eig,    (5)
```

where `h_m[x_i,x_j]` is the first divided difference and its diagonal value
is `h_m'(x_i)`. For `k=0`, equation (5) equals `M_m`. The normalized segment
moments are

```text
f_k = M_(1,k)/M_1.                                (6)
```

Equations (1)-(6) are exact within the chosen angular basis. No long-chain
ansatz or dominant-eigenvalue approximation is used.

## Infinite phase equations

At prescribed molecular density `rho`, solve for

```text
(w_2,w_4,...,w_M,lambda_eff)
```

using

```text
0 = w_2-2d rho kappa_2 f_2+U rho f_2/5,
0 = w_k-2d rho kappa_k f_k,  k>=4,
0 = M_1/rho-1.                                    (7)
```

The physical multiplier and pressure are

```text
lambda_phys = lambda_eff-2d rho kappa_0,
Pi = N_1+d rho^2 sum_k kappa_k f_k^2
     -(U/2)rho^2 S^2,
S = f_2/sqrt(5).                                  (8)
```

The isotropic branch is analytic. With `A=exp(-beta J)` and geometric ratio
`r`,

```text
rho = A r/(1-r)^2,
N_I = A r/(1-r),
lambda_phys,I = -log r-2d rho kappa_0.            (9)
```

## Infinite coexistence

Use the ordered finite-`Lmax` root only as an initial branch seed. Solve the
infinite nematic equations (7), eliminate the isotropic density through
multiplier equality, and continue the ordered branch through pressure sign
changes. Select the low-density I-to-N crossing for which

```text
Pi_I-Pi_N = 0.                                    (10)
Pi_I-Pi_N: positive -> negative as rho_N increases. (11)
```

Retain reverse N-to-I crossings as diagnostics rather than silently selecting
the crossing nearest the initial seed.

An accepted root must satisfy:

- phase residual below the requested tolerance;
- pressure and physical multiplier residuals below tolerance;
- `rho_N > rho_I` and `S_N > 0`;
- both geometric tail exponents negative;
- modal refinement passes independently of any length cutoff.

The solver must reject a converged isotropic stationary point when following
the ordered branch.

## Interfaces

Create `src/chromonic/chapter5_wlc_infinite.py` with:

```text
evaluate_chapter5_wlc_spectral_population(..., minimum_length=1)
evaluate_chapter5_wlc_infinite_phase_residual(...)
solve_chapter5_wlc_infinite_phase(...)
evaluate_chapter5_wlc_infinite_isotropic_state(...)
solve_chapter5_wlc_infinite_coexistence(...)
```

The new module reuses `Chapter5WLCBasis` and the existing propagator
eigensystem. It does not alter finite-support composition APIs.

## Verification gates

1. Spectral `N_1`, `M_1`, `K_1`, and every orientational mode agree with an
   explicit long finite sum.
2. Tail moments at `m=Lmax+1` equal complete moments minus the explicit sum
   through `Lmax`.
3. `P0` orientational mass equals `M_m` to roundoff.
4. A nonnormalizable spectrum is rejected before any geometric denominator
   is evaluated.
5. Infinite isotropic formulas reproduce direct geometric sums.
6. Nonzero-`U` infinite nematic phase roots close all equations.
7. Infinite coexistence roots close multiplier and pressure equality and
   retain nonzero order.
8. Finite `Lmax=10,20,40` roots approach the infinite root in the direction
   predicted by their exact omitted mass.
9. Modal refinement distinguishes an angular cutoff error from the removed
   length cutoff.
10. Existing finite-cutoff and `U=0` tests remain unchanged.
11. A high-density ordered seed recovers the same low-density I-to-N crossing
    and reports any intervening reverse crossing.

## Claim boundary

If all gates pass, the aggregate-length cutoff is removed exactly for the
finite-modal, axisymmetric, second-virial annealed WLC theory. This establishes
an infinite-length Chapter 5 binodal for the tested parameter region.

It does not establish the `M -> infinity` angular limit, the
`l_p -> infinity` singular limit, non-axisymmetric order, finite packing, or
material-specific Chapter 6 interactions.
