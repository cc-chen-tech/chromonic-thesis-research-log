# Core Theory Next Derivation Design

## Purpose

This note records the correction in direction: the next work should not be
another data or scan pipeline. The target is to turn the unresolved thesis
formulas into closed mathematical problems, then use numerical methods only
where the formulas are genuinely nonlinear.

The PDF locations checked in this pass are:

```text
Chapter 5 Onsager single phase:
  PDF pages 117-125 / thesis pages 102-110

Chapter 5 I-N coexistence:
  PDF pages 126-129 / thesis pages 111-114

Chapter 6 cylinder entropy:
  PDF pages 144-153 / thesis pages 129-138

Chapter 10 chromonic future research:
  PDF pages 249-250 / thesis pages 234-235
```

## 1. Chapter 5 Onsager Self-Consistency

The thesis problem is the coupled system for the Onsager field and the length
multiplier:

```text
H(theta), beta lambda_1.
```

The important structure is:

```text
f_l(theta) = exp[-2 d rho l H(theta)] / Z_l[H]

Z_l[H] = integral exp[-2 d rho l H(theta)] d cos(theta)

n_l / N_m =
  exp[-beta(J + lambda_1 l)] exp[d rho H_excl^2] Z_l[H].
```

Using the definition of `H`, the definition-consistent residual keeps the
length factor in the numerator:

```text
H(Omega) =
  [sum_l l exp[-beta lambda_1 l]
      integral k(Omega, Omega')
        exp[-2 d rho l H(Omega')] dOmega']
  /
  [sum_l exp[-beta lambda_1 l] Z_l[H]].
```

The printed quotient in the thesis drops that `l`. Since the immediately
preceding definition of `H` contains `l`, the omitted-`l` expression should be
treated as a textual variant or erratum check, not as the default physical
model.

Closed finite problem:

```text
unknowns = h_i = H(mu_i), beta lambda_1

R_i = h_i - T_i(h, beta lambda_1)

R_lambda = -beta J + d rho H_excl^2 + log(sum_l exp[-beta lambda_1 l] Z_l)

solve R = 0.
```

What can be analytic:

```text
Ghat / Onsager kernel -> spherical harmonics
uniaxial apolar reduction -> even Legendre modes
linear instability -> P2 channel
```

What cannot be analytic in the same way:

```text
finite nematic state:
  exp[-2 d rho l H(mu)] couples all modes and all retained lengths

normalization:
  beta lambda_1 is coupled to H through Z_l[H] and H_excl^2
```

Therefore the correct answer to the original `Ghat`, `H(theta)`,
`lambda_1` issue is:

1. Use Legendre modes to diagonalize the linear kernel and locate the `P2`
   instability.
2. Use a finite nonlinear residual for the actual nematic state.
3. Use natural iteration or damped Newton only after the residual is written
   from the thesis definitions.

## 2. Chapter 5 I-N Coexistence and Length Fractionation

The thesis writes separate isotropic and nematic aggregate populations:

```text
n_I,l
n_N,l
f_l^N(theta).
```

Those formulas alone do not yet define a physical binodal. A real I-N solution
has to come from one phase-resolved free-energy density:

```text
mu_l^I = mu_l^N       for all retained l
Pi_I = Pi_N
rho_l^parent = (1 - v) rho_l^I + v rho_l^N
nematic ODF stationarity
```

where

```text
mu_l^alpha = partial f_alpha / partial rho_l^alpha
Pi_alpha = sum_l rho_l^alpha mu_l^alpha - f_alpha.
```

The current finite problem should therefore be a common-tangent/root problem in
length-resolved densities and nematic modal variables, not a branch comparison
or a low-order projection only.

The recent numerical work is useful only insofar as it has exposed the missing
thermodynamic channels:

```text
aggregate standard-potential shift: a_N
molecular/stacking length slope:    k_N
osmotic/grand-potential offset:     omega_N
```

The next theory task is to derive those three outputs from one physical
free-energy term, not to tune them independently.

## 3. Chapter 6 Arbitrary-Orientation Cylinder Entropy

Chapter 6 gives a less-dilute aligned-cylinder entropy with

```text
g(L) = 2L - 1.
```

Chapter 10 asks how to remove the assumption that all cylinders are aligned.
The open issue is not just to paste the Onsager excluded volume into the
aligned formula. The continuous Onsager angular part is

```text
V_ex(Omega, Omega') = 2 L^2 D |sin gamma|,
```

which vanishes for exactly parallel slender rods. The aligned Chapter 6
`g(L)` is instead a lattice/endcap/free-line occupancy factor. The correct
bridge is therefore:

```text
g_eff[f] =
  g_parallel_lattice(L)
  + Delta g_orientation[f],

Delta g_orientation[f] proportional to
  integral integral f(Omega) f(Omega')
    |sin gamma| dOmega dOmega'.
```

Acceptance checks:

```text
aligned limit:
  Delta g_orientation[f] -> 0
  g_eff[f] -> g_parallel_lattice(L)

isotropic limit:
  Delta g_orientation[f] uses <|sin gamma|> = pi/4

nematic limit:
  orientational entropy and excluded-cell penalty compete variationally.
```

Only after this bridge is explicit should the Chapter 6 entropy be used inside
the unified I-N free energy.

## 4. Unified Onsager / Maier-Saupe / Solvent Free Energy

The minimal phase-resolved object is:

```text
F =
  F_stack
  + F_mix
  + F_orient
  + F_excluded
  + F_meanfield
  + F_solvent/counterion/crowding.
```

For each phase:

```text
beta f_alpha =
    sum_l rho_l^alpha [log rho_l^alpha - 1]
  + beta J_alpha sum_l rho_l^alpha
  + sum_l rho_l^alpha
      integral f_l^alpha log(4 pi f_l^alpha) dOmega
  + beta f_excluded,alpha
  + beta f_MS,alpha
  + beta f_solvent,alpha.
```

Every added physical mechanism must pass the derivative test:

```text
given beta f_mech:
  produce mu_l = partial f_mech / partial rho_l
  produce Pi = sum_l rho_l mu_l - f_mech.
```

Pressure-only offsets and chemical-potential-only shifts are diagnostics. They
are not final theory unless they are integrated into such a free-energy term.

## 5. Role of 2019-Present Work

The post-2019 literature helps decide how to close the thesis equations:

- De Michele/Cuetos 2019 gives the modern self-assembly-driven nematic
  scaffold: orientational entropy, excluded volume, finite-density
  Parsons-Lee-style correction, and coexistence through chemical potentials
  and pressure.
- Berger 2024 supports solving ODFs by natural iteration / grid or modal
  methods rather than treating the finite nematic state as a closed analytic
  eigenproblem.
- 2020-present chromonic simulation and solvent/counterion/crowding papers
  should enter only as candidate free-energy terms for `J_eff`, `D_eff`,
  screening, counterion release, or osmotic/crowding activity.

They do not replace Lu's length-resolved equations. They constrain the method
and the physical terms that can be added without breaking thermodynamics.

## Immediate Derivation Sequence

1. Freeze the definition-consistent Chapter 5 residual as the main equation and
   keep the printed omitted-`l` version only as an erratum check.
2. Derive the `P2` linearization from that residual and state why the higher
   modes are nonlinear corrections.
3. Treat the modal nonlinear root as the single-phase backend.
4. Write the I-N root as a length-resolved common-tangent problem with
   `mu_l`, `Pi`, lever rule, and nematic stationarity.
5. Derive the Chapter 6 bridge
   `g_eff[f] = g_parallel_lattice(L) + Delta g_orientation[f]`.
6. Only then map solvent, salt, counterion, and crowding mechanisms into
   `F_solvent/counterion/crowding` and test whether one physical term supplies
   the required `(a_N, k_N, omega_N)` signs.
