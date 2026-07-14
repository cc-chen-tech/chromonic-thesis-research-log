# Chapter 6 full-sphere annealed WLC coexistence

## Scope

This stage closes the finite-modal, full-`S^2`, annealed WLC coexistence
problem without a maximum aggregate length. It does not add salt, solvent,
counterion, crowding, or phenomenological osmotic offsets.

The calculation distinguishes three statements that must not be conflated:

1. an Euler equation has a stationary root;
2. the root is a tested local minimum and the lowest free-energy root among
   the sampled symmetry-distinct seeds;
3. two such phases satisfy equal physical monomer multiplier and pressure.

Only the third statement defines the reported binodal.

At a fixed-density stationary point, differentiating the reduced free energy
through the field-induced segment modes gives

```text
grad_h F_red = -M [dm/dh]^T R_h,
H_red = -M [dm/dh]^T [dR_h/dh]  when R_h=0.
```

This response-Jacobian identity supplies the complete reduced Hessian with a
number of reduced-state evaluations linear in the number of harmonic fields.
For the degree-4 diagnostic, it agrees with direct second differences of the
free energy to a maximum matrix error of about `2.6e-7`.

## Thermodynamic elimination

For fixed molecular density `M` and full-sphere harmonic field `h`, aggregate
activity is eliminated from

```text
R_a = log(a) + beta J + b M + 2 c N = 0,
lambda_e > epsilon_max(h).
```

The resulting reduced free energy is tested under harmonic perturbations.
At one accepted ordered density `M_N`, the analytic isotropic branch is then
solved from

```text
R_mu = lambda_I(M_I) - lambda_N = 0.
```

Because `beta mu_m = -lambda`, this is monomer chemical-potential equality.
Reaction equilibrium then enforces equality for every aggregate length. The
remaining scalar coexistence equation is always

```text
R_Pi = Pi_I - Pi_N = 0.
```

Only adjacent valid samples of the original ordered-density sequence may
bracket this pressure residual. An invalid point interrupts the branch and
cannot be skipped.

From the second scan point onward, the accepted root is specifically the root
reached from the preceding continuation field, not an independently selected
rotated or competing root. Bisection additionally bounds the relative change
of the per-degree harmonic norm signature; the benchmark maximum is below the
configured `0.35` continuity gate.

## Zero-endcap benchmark

The benchmark parameters are

```text
beta = 1, J = 0.3, g = 0.7, b = c = 0,
l_p = 10, U = 0.4.
```

| Harmonic cutoff | `M_I` | `M_N` | `S_2,N` | status |
|---:|---:|---:|---:|---|
| 4 | 1.6692544974 | 2.2610437393 | 0.6454 | converged |
| 8 | 1.6259087894 | 2.7273517609 | 0.7684 | converged |

The degree-4 result agrees with the current Chapter 5 axisymmetric solver to
better than `4e-8` in density. The degree-8 result agrees with the recorded
Chapter 5 reference within `2e-6` in density. The larger degree-4-to-8 phase
density shift is `0.46630802`. This is physical numerical evidence that degree
4 is only an implementation benchmark, not a modal-converged phase boundary.

The more tightly solved current Chapter 5 degree-4 reference is
`(1.6692544894, 2.2610436956)`. Older logs rounded the nematic value to
`2.26104455`; that last-digit difference was a solver-tolerance artifact.

## Exact length-fractionation law

For every requested integer length,

```text
rho_n = a exp(-lambda_e n) Q_n(h).
```

Direct sums through `n=200` reconstruct both exact aggregate and molecular
moments in each phase with relative error below `2e-12`. At the degree-4
binodal,

```text
<n>_N / <n>_I = 1.52653708,
Delta_tau = tau_N - tau_I = 0.32221840 > 0.
```

The first explicitly reconstructed enriched integer length is `n=4`.

The spectral tail therefore gives the asymptotic law

```text
rho_n,N / rho_n,I ~ C exp(Delta_tau n).
```

This proves, within the finite harmonic closure, that sufficiently long
aggregates are exponentially enriched in the nematic phase. It is stronger
than observing enrichment over a finite plotted length range: the sign follows
from the exact dominant transfer exponents.

## Lever rule

For a parent molecular density inside the tie line,

```text
phi_N = (M_0 - M_I) / (M_N - M_I),
phi_I = 1 - phi_N.
```

Endpoint and midpoint tests reconstruct the parent density to machine
precision. Parent densities outside the coexistence interval are rejected.

## Finite-spherocylinder boundary

For `beta=1`, `J=0.4`, `l_p=10`, `U=10`, degree 4, and ordered samples
`M_N=(0.7, 0.5)`, the finite-spherocylinder geometry gives:

| Diameter | pressure residuals `Pi_I-Pi_N` | result |
|---:|---|---|
| 0.03 | `+1.23231253, +0.48335060` | bounded no bracket |
| 0.05 | `+1.22805820, +0.48178656` | bounded no bracket |
| 0.08 | `+1.22130571, +0.47930444` | bounded no bracket |

Both sampled points are stationary, ordered, normalizable, sampled-preferred,
and tested locally stable. No pressure bracket exists on the reproducible
sampled interval `0.5 <= M_N <= 0.7`. Therefore no finite-diameter binodal is
claimed from this parameter family.

## Stability finding

At the diagnostic point `M=0.5`, diameter `0.05`, and `U=40`, the lowest
sampled ordered Euler root has a negative eigenvalue in the complete reduced
Hessian at degree 4 (about `-1.10e-3`). Tightening activity tolerance and
changing the perturbation step does not remove it. The same setup at `U=10`
has an unstable isotropic root and a tested-stable lower-free-energy ordered
root. Rotated copies agree in the full Hessian spectrum within `3e-8`.

This is why stationarity alone cannot select the phase. Strong ordering can
turn a low-order modal root into a saddle even when its residual is tiny.

## Claim boundary

The implementation is exact in aggregate length and supports arbitrary apolar
orientation within the retained harmonic basis. It is not exact in harmonic
degree or sphere quadrature. The degree-8 drift, the finite-diameter
no-bracket result, and the strong-order saddle must remain visible in any
paper-level claim.

The defensible result is:

> Full-sphere annealed WLC coexistence, exact length fractionation, and the
> molecular lever rule are closed at fixed harmonic cutoff; long-chain
> nematic enrichment follows from a positive exact tail-exponent difference.

It is not yet defensible to claim a modal-converged Chapter 6 finite-cylinder
binodal.

## Full-sphere stability refinement

The axisymmetric zero-endcap coexistence root has now been tested against the
complete retained full-sphere Hessian at degrees 4, 8, and 12. Axial symmetry
separates the Hessian into signed-`m` blocks. After constructing the two
analytic infinitesimal-rotation tangents in `m=+1` and `m=-1` and projecting
their span from the Hessian, the minimum physical curvatures are

```text
L=4:  0.19586250,
L=8:  0.02708677,
L=12: 0.01316137.
```

Every retained arbitrary-orientation mode is therefore locally stable at all
three cutoffs. The two Goldstone curvatures remain near `1.3e-7`, their
Hessian-vector residuals stay below `3.4e-7`, cross-block leakage stays below
`7.9e-8`, and halving the finite-difference step changes the combined
diagnostic by less than `2.5e-7`.

The degree-8 to degree-12 binodal drift is much smaller than the degree-4 to
degree-8 drift, but the softest physical curvature also decreases and occurs
in the terminal `|m|=L` block. Thus this closes finite-modal local stability,
not a uniform continuum stability gap. See
`2026-07-14-chapter6-wlc-axisymmetric-stability.md`.
