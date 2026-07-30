# Chapter 5 Annealed WLC Isotropic-Nematic Bifurcation

## Result in one sentence

The annealed WLC isotropic spinodal is an exact scalar susceptibility condition:

```text
(d pi/16) sum_l l rho_l chi_l(3/l_p) = 1,
```

where the rigid response `chi_l=l` is replaced at finite persistence by a
single-chain response that saturates at `2 l_p/3` for long chains.  This gives
an analytic mechanism by which flexibility removes unbounded long-chain
amplification at linear order.

This is a spinodal result, not the first-order I-N binodal.

## Relation to the existing WLC model

The calculation starts from the same homogeneous, apolar, uniaxial WLC
functional and normalization used by `chapter5_wlc.py`.  It does not introduce
a Gaussian ODF, a tail penalty, or a fitted parameter.  The propagator route is
consistent with the annealed semiflexible theory of
[Wensink (2019)](https://arxiv.org/abs/1910.01497) and the spherical-harmonic
WLC representation used by
[MacPherson (2022)](https://arxiv.org/abs/2207.07188), but the geometric
annealed spinodal and its high-stiffness expansion below are derived directly
in the thesis conventions.

Use the orthonormal half-range basis

```text
phi_n(mu) = sqrt(4n+1) P_(2n)(mu),
K[phi_n] = kappa_(2n) phi_n,
kappa_2 = -pi/32.
```

At zero nonconstant field, the WLC generator is diagonal:

```text
A_0 phi_n = -a_(2n) phi_n,
a_L = L(L+1)/(2 l_p).
```

The annealed isotropic distribution is geometric,

```text
rho_l = q r^l,
q = exp(-beta J),
rho = sum_l l rho_l.
```

It does not depend on `l_p`: at zero field the constant WLC mode has unit
partition factor for every contour length.

## Exact single-chain response

Perturb one angular mode by a field `w_L phi_(L/2)`.  Orthogonality gives

```text
T_L,00 = 0,
T_L,0L = 1.
```

The quadratic return path of the partition function is therefore

```text
log Qbar_l = w_L^2 I_l(a_L) + O(w_L^3),
I_l(a) = integral_0^l (l-s) exp(-a s) ds
       = l/a-[1-exp(-a l)]/a^2.
```

Because the segment ODF mode is the field derivative

```text
f_l,L = -(1/l) partial log Qbar_l/partial w_L,
```

the linear response is

```text
f_l,L = -chi_l(a_L) w_L + O(w_L^2),
chi_l(a) = 2/a - 2[1-exp(-a l)]/(a^2 l)
         = 2l[a l-1+exp(-a l)]/(a l)^2.
```

The two decisive limits are

```text
a l << 1:
chi_l = l-a l^2/3+a^2 l^3/12+O(a^3 l^4),

l >> l_p at fixed L:
chi_l -> 2/a_L.
```

For `L=2`, the long-chain value is `2 l_p/3`.  A rigid aggregate rotates as a
single object, so its gain grows with `l`.  A WLC longer than its tangent
correlation length cannot continue to gain orientational coherence in direct
proportion to total contour length.

## Diagonal modal spectrum

The total segment mode is

```text
F_L = rho^(-1) sum_l l rho_l f_l,L.
```

Linearization of

```text
w_L = 2 d rho kappa_L F_L
```

gives

```text
R_L = (1-g_L) w_L,
g_L = -2d kappa_L sum_l l rho_l chi_l(a_L).
```

The mass equation has no term linear in a nonconstant angular field.  Thus the
field block is diagonal and the annealed multiplier does not enter the linear
nematic eigenvector.  `P2` is the leading mode because it combines the largest
negative Onsager eigenvalue with the slowest nonconstant WLC relaxation rate.

The `P2` instability condition is

```text
(d pi/16) sum_l l rho_l chi_l(3/l_p) = 1.       (1)
```

This is the WLC replacement for the rigid second-length-moment criterion.

## Infinite-support closed form

For `0<r<1`, define the molecular-weighted susceptibility

```text
chi_bar = [sum_l l q r^l chi_l]/rho.
```

The geometric sums close exactly:

```text
chi_bar(r,a)
  = 2/a [1-(1-r)(1-exp(-a))/(a(1-r exp(-a)))].   (2)
```

The isotropic mean aggregate length and ratio are

```text
m = [1+sqrt(1+4 rho/q)]/2,
r = 1-1/m.
```

Consequently the infinite-support spinodal is the scalar equation

```text
(d pi/16) rho chi_bar(r(rho),3/l_p) = 1.         (3)
```

No angular or length discretization remains in (3).

## New asymptotic laws

### Rigid annealed limit

Taking `l_p -> infinity` in (2) gives

```text
chi_bar_0 = (1+r)/(1-r)
          = 2m-1
          = sqrt(1+4 rho/q).
```

The rigid spinodal solves

```text
(d pi/16) rho_0 sqrt(1+4 rho_0/q) = 1.           (4)
```

For `rho_0/q >> 1`,

```text
rho_0 ~ [8 sqrt(q)/(pi d)]^(2/3).
```

This displays the annealed-assembly enhancement explicitly: the instability is
controlled by density times a length moment, not density alone.

### High-stiffness correction

Expanding the single-chain response gives

```text
chi_bar = S_2/S_1-(a/3)S_3/S_1+O(a^2),
a=3/l_p.
```

For the geometric distribution,

```text
S_2/S_1 = 2m-1,
S_3/S_1 = 6m^2-6m+1.
```

Differentiating the rigid condition with respect to density produces the
cancellation

```text
d[rho(2m-1)]/d rho = (6m^2-6m+1)/(2m-1).
```

The critical density therefore has the compact expansion

```text
rho_c(l_p)
  = rho_0 [1+(2m_0-1)/l_p+O(l_p^-2)].            (5)
```

Finite flexibility raises the isotropic instability density.  Both the sign
and coefficient follow from the chain propagator and annealed mass balance.

### Long-chain flexible limit

At fixed finite `l_p`, take `r -> 1`:

```text
chi_bar -> 2l_p/3,
rho_c -> 24/(pi d l_p).                            (6)
```

Equation (6) is a limiting law, not the `J=0` spinodal: reaching it also
requires an isotropic distribution dominated by chains much longer than
`l_p`.  Its significance is the removal of the rigid divergence with mean
chain length.

## Generated results

Reproduction command:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_bifurcation.py
```

For `beta=1`, `J=0`, and `d=1`:

| `l_p` | `rho_spinodal` | `r_c` | `m_c` | `chi_bar` | high-stiffness estimate | relative error |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3.767084 | 0.600681 | 2.504266 | 1.351963 | 3.482709 | -7.55e-2 |
| 5 | 2.919415 | 0.561458 | 2.280285 | 1.744513 | 2.803648 | -3.97e-2 |
| 10 | 2.326188 | 0.524952 | 2.105051 | 2.189401 | 2.294352 | -1.37e-2 |
| 30 | 1.958589 | 0.496509 | 1.986132 | 2.600320 | 1.954822 | -1.92e-3 |
| 100 | 1.836332 | 0.485706 | 1.944414 | 2.773440 | 1.835986 | -1.89e-4 |
| 300 | 1.802072 | 0.482537 | 1.932505 | 2.826169 | 1.802033 | -2.15e-5 |
| 1000 | 1.790153 | 0.481419 | 1.928339 | 2.844985 | 1.790149 | -1.95e-6 |
| 3000 | 1.786754 | 0.481099 | 1.927149 | 2.850397 | 1.786754 | -2.17e-7 |

The rigid endpoint is

```text
rho_0 = 1.78505624826,
m_0 = 1.92655397664.
```

For `l_p=1000,2000,4000`, the scaled remainder

```text
[rho_exact-rho_first_order] l_p^2/rho_0
```

is

```text
1.9570568, 1.9579479, 1.9583937.
```

Its convergence to a constant independently confirms the `O(l_p^-2)`
remainder in (5).

## Cutoff and full-residual checks

The finite-cutoff spinodal relative errors at `Lmax=20` are only

```text
l_p=3:   7.87e-5
l_p=10:  2.63e-5
l_p=100: 2.13e-5.
```

At `Lmax=40` they are below `6.2e-9`, and at `Lmax=80,160` they reach floating
point agreement with the infinite geometric sum for this parameter set.

At the `l_p=10`, `Lmax=160` spinodal, direct central differentiation of the
full nonlinear `chapter5_wlc.py` residual gives

```text
maximum analytic/numerical diagonal error = 6.10e-13,
maximum off-diagonal modal derivative     = 8.40e-13,
maximum field-to-mass derivative          = 9.55e-11.
```

Every reproduction case identifies angular degree 2 as the leading mode.
These checks validate the susceptibility normalization, Onsager eigenvalue,
diagonalization, and absence of linear multiplier coupling in one test.

## Relation to the previously computed binodal

The earlier WLC coexistence calculation found finite-persistence binodals and
normalizable nematic tails.  The present spinodal is a separate local-stability
surface.  For example:

| `l_p` | coexistence `rho_I` | coexistence `rho_N` | isotropic spinodal |
|---:|---:|---:|---:|
| 3 | 3.252949 | 3.585312 | 3.767084 |
| 10 | 1.971581 | 2.365523 | 2.326188 |
| 30 | 1.556259 | 2.277028 | 1.958589 |
| 100 | 1.315598 | 2.621979 | 1.836332 |

The separation between coexistence and instability confirms that a linear
criterion cannot replace the binodal solve.  It now supplies the controlled
baseline needed to derive a weak-order length-fractionation law and, later, a
nonlinear amplitude equation.

## Claim boundary and next derivation

Established:

- an exact finite-persistence single-chain orientational susceptibility;
- a diagonal even-Legendre isotropic spectrum with `P2` leading;
- an infinite-support analytic annealed-WLC spinodal;
- the rigid annealed moment law;
- the first high-stiffness correction and its `O(l_p^-2)` numerical proof;
- the finite-correlation-length mechanism that saturates long-chain gain.

Not established:

- whether the I-N transition is continuous or first order from this expansion;
- the nonlinear nematic amplitude near the spinodal;
- the coexistence length-fractionation law;
- a uniform `l_p -> infinity` expansion of the full binodal.

The next derivation should expand

```text
rho_l^N/rho_l^I
```

through the first nonzero order in the nematic field.  Since `log Qbar_l` has
no linear term and begins with `w_2^2 I_l(3/l_p)`, fractionation begins at
quadratic order and is controlled by the same increasing function `I_l`.
That route can prove long-chain enrichment and produce a scaling law without
fitting the existing binodal table.
