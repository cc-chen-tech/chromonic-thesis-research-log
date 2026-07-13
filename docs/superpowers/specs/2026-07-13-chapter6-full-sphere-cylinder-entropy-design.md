# Chapter 6 Full-Sphere Cylinder Entropy Design

## Objective

Close the homogeneous arbitrary-orientation part of the Chapter 6 rigid-cylinder
problem without assuming a director or an axisymmetric ODF. The result must:

1. connect the thesis aligned-cell entropy to a controlled virial expansion;
2. use orientation-resolved number densities on the full sphere;
3. retain the complete finite-spherocylinder excluded volume;
4. combine Onsager exclusion and Maier-Saupe attraction in one Helmholtz
   functional;
5. expose and solve the corresponding full-sphere Euler-Lagrange equations;
6. state explicitly which finite-density corrections remain open.

This stage does not add salt, counterion, crowding, or fitted material
parameters.

## Why the existing Chapter 6 draft is insufficient

The untracked `chapter6_entropy.py` draft uses an axisymmetric Gauss-Legendre
grid. Its ODF depends only on `mu=cos(theta)` and the azimuthal dependence is
integrated out of the Onsager kernel. It therefore cannot represent general
`m != 0` modes, a rotated biaxial perturbation, or an arbitrary laboratory-frame
ODF. It also inserts an ODF-averaged excluded-cell count into the aligned
combinatorial formula. That substitution is not an exact counting identity,
because the excluded cells depend on both particle orientations.

The new implementation is a focused tracked module and does not modify or
adopt that untracked draft.

## Controlled bridge from the thesis cell entropy

For `N` aligned cylinders, placement volume `M`, and aligned excluded-cell
count `g`, the Chapter 6 less-dilute free energy is the negative of the thesis
mixing entropy:

```text
beta F_cell = N log(N/M) + (M-Ng)/g log(1-Ng/M).                 (1)
```

Writing `x=Ng/M` and expanding at fixed `g` gives

```text
beta F_cell
  = N[log(N/M)-1]
    + N^2 g/(2M)
    + N^3 g^2/(6M^2)
    + O(x^4 M/g).                                               (2)
```

The first two terms are exactly ideal translational mixing plus a second
virial excluded-volume term. Equation (2), rather than a direct replacement
`g -> <g(Omega,Omega')>`, supplies the controlled route to arbitrary
orientation. The implementation will expose a ledger comparing (1) with the
quadratic approximation and verify the cubic remainder.

## Full-sphere variables and normalization

Use the normalized isotropic measure

```text
dmu_0 = dOmega/(4 pi),       integral dmu_0 = 1.                (3)
```

For species `a`, let `rho_a` be its aggregate number density and `f_a(Omega)`
its ODF:

```text
f_a >= 0,                    integral f_a dmu_0 = 1,
psi_a(Omega) = rho_a f_a(Omega).                                (4)
```

The combined translational and orientational ideal free energy is then one
orientation-resolved expression:

```text
beta F_id/V
  = sum_a integral psi_a(Omega)[log psi_a(Omega)-1] dmu_0
  = sum_a rho_a[log rho_a-1+integral f_a log f_a dmu_0].        (5)
```

The isotropic ODF is `f=1`. Head-tail-symmetric cylinders require
`f_a(Omega)=f_a(-Omega)`; the numerical evaluator rejects non-apolar inputs
rather than silently changing them.

## Full finite-spherocylinder exclusion

For cylindrical lengths `L_a`, common diameter `D`, and relative angle
`gamma`, use the exact pair excluded volume already validated by the tracked
Chapter 6 spherocylinder module:

```text
E_ab(gamma)
  = pi D^2(L_a+L_b) + 4 pi D^3/3
    + 2 D L_a L_b |sin gamma|.                                 (6)
```

The hard-particle excess free energy is

```text
beta F_ex/V
  = 1/2 sum_ab rho_a rho_b
      integral integral f_a(Omega) f_b(Omega')
      E_ab(gamma) dmu_0 dmu_0'.                                (7)
```

Equation (7) is exact through second order in density. It contains the thesis
future-work Onsager term in the slender-rod limit, but it also retains the
orientation-independent end and diameter contributions needed for finite
cylinders. The parallel limit removes only the `|sin gamma|` term; it does not
remove the finite-cylinder end contribution.

## Rotationally invariant Maier-Saupe term

Define the segment orientation density

```text
h(Omega) = sum_a rho_a L_a f_a(Omega).                           (8)
```

The unified mean-field attraction is

```text
beta F_MS/V
  = -U/2 integral integral h(Omega)h(Omega')
      P2(Omega dot Omega') dmu_0 dmu_0'.                        (9)
```

For an axisymmetric state, (9) becomes

```text
beta F_MS/V = -U/2 [sum_a rho_a L_a S_a]^2,                    (10)
```

which is the normalization used by the existing Chapter 6 spherocylinder
functional. In a general frame, define

```text
Q_a = integral f_a(Omega)(3 uu-I)/2 dmu_0,
<P2>_ab = (2/3) Q_a:Q_b.                                       (11)
```

Equation (11) evaluates (9) without selecting a director.

## Unified homogeneous Helmholtz functional

The implemented functional is

```text
beta F/V
  = beta J sum_a rho_a
    + sum_a rho_a(log rho_a-1)
    + sum_a rho_a integral f_a log f_a dmu_0
    + beta F_ex/V
    + beta F_MS/V.                                               (12)
```

Optional hard-sphere solvent terms may be evaluated only as an inert bridge to
the already tracked spherocylinder ledger; they are not scanned or interpreted
as a new solvent mechanism in this stage.

## Euler-Lagrange equations

At fixed aggregate densities, variation of (12) with respect to `f_a`, under
the normalization constraint, gives

```text
log f_a(Omega) + 1
  + sum_b rho_b 2D L_a L_b
      integral f_b(Omega') |sin gamma| dmu_0'
  - U L_a sum_b rho_b L_b
      integral f_b(Omega') P2(cos gamma) dmu_0'
  = lambda_a.                                                    (13)
```

Equivalently,

```text
f_a(Omega) = Z_a^-1 exp[-V_a(Omega)],                            (14)
```

where `V_a` contains the Onsager and Maier-Saupe fields from (13). A damped
log-ODF fixed-point solver with free-energy backtracking will solve (14). The
reported stationarity residual is the left side of (13) minus its
`f_a`-weighted gauge constant.

## Numerical representation

Use a tensor-product full-sphere quadrature:

```text
mu_i, w_i  = Gauss-Legendre nodes and weights,
phi_j      = 2 pi j/N_phi,
w_ij       = w_i/(2 N_phi).                                     (15)
```

`N_phi` must be even so every node has an exact antipodal partner. Kernel
actions are evaluated in target blocks, avoiding a persistent dense
`N_Omega x N_Omega` allocation. This representation can hold arbitrary
apolar ODF values and does not truncate to `m=0`.

## Verification gates

1. Sphere weights sum to one, directions have unit norm, and the antipodal map
   is exact and involutive.
2. The isotropic averages satisfy `<|sin gamma|>=pi/4` and `<P2>=0`.
3. A real nonaxisymmetric `Y_22` mode has Onsager eigenvalue `-pi/32` and
   Maier-Saupe kernel eigenvalue `1/5`.
4. A generic rotated biaxial apolar ODF has rotation-invariant ideal,
   excluded-volume, and Maier-Saupe free energies within quadrature error.
5. An axisymmetric ODF agrees with the tracked Legendre spherocylinder
   functional term by term within angular-cutoff error.
6. Directional finite differences of the free energy agree with the analytic
   Euler field for every species.
7. Fixed-count ODF iteration lowers the free energy and reduces the full-sphere
   stationarity residual.
8. Increasing alignment lowers the angular excluded-volume average while the
   orientational entropy cost increases; the angular term tends toward zero.
9. The aligned thesis cell free energy differs from its virial approximation
   by `N^3 g^2/(6M^2)+o(N^3/M^2)`.
10. Negative densities, invalid quadratures, non-apolar ODFs, and invalid
    geometry are rejected.
11. The strongly aligned Watson pair average converges under a three-level
    full-sphere angular-cutoff refinement.
12. A finite-density, generically directed state preserves apolarity through
    the complete solver iteration, rather than only at initialization.
13. A strong Maier-Saupe field is solved in normalized log-ODF variables, so
    physically tiny probabilities below floating-point linear support do not
    destroy the Euler residual.

## Relation to 2019-present work

The low-density full-ODF functional is the controlled baseline, not the final
dense-fluid approximation. Recent work such as El Moumane, te Vrugt, Lowen,
and Wittmann, *J. Chem. Phys.* **160**, 094903 (2024),
doi:10.1063/5.0188117, uses fundamental-measure theory to retain general
orientational order for hard cylinders and related bodies. That supports full
orientation resolution as the correct state space, while also showing that a
finite-density FMT layer is the appropriate later extension. Adding FMT now
would mix the unresolved full-sphere baseline with a larger approximation and
would obscure the exact thesis-to-virial bridge.

## Claim boundary

Established by this stage:

- a controlled low-density continuation of the thesis aligned-cell entropy;
- the homogeneous arbitrary-apolar-ODF rigid-spherocylinder functional whose
  hard-particle excess is exact through second order in density;
- a rotationally invariant combination of that Onsager term with a
  phenomenological quadratic Maier-Saupe mean field;
- its analytic variational derivative and a full-sphere fixed-count
  stationary-root solver;
- reduction to isotropic and axisymmetric limits, plus explicit angular-cutoff
  and strong-field numerical gates in the tested regimes.

Not established:

- an exact arbitrary-orientation lattice count at finite packing fraction;
- a full fundamental-measure or scaled-particle functional;
- spatially modulated smectic, columnar, crystalline, or interfacial phases;
- the annealed chain-length binodal after replacing the Chapter 5 angular
  sector with this full-sphere representation;
- solvent, salt, counterion, or crowding mechanisms.
- classification of every stationary root as a local or global free-energy
  minimum; that requires stability analysis and competing initializations.
