# Chapter 6 Maier-Saupe Cloud Root

## Question

The hard-cylinder Chapter 6 cloud/shadow root closes only the trivial
identical-phase solution. The next question is whether adding Maier-Saupe
orientational attraction to the same free-energy, ODF, and thermodynamic
interface can generate a nontrivial I-N cloud/shadow split.

## Coupling

The implemented length-dependent mean-field term is

```text
F_MS = -1/2 epsilon M_2^2
M_2 = sum_l rho_l L_l S_l
S_l = integral f_l(mu) P_2(mu) dmu.
```

It contributes to the ODF Euler field as

```text
- epsilon L_l M_2 P_2(mu)
```

and to the fixed-ODF chemical potential as

```text
mu_l,MS = - epsilon L_l S_l M_2.
```

The pressure contribution from the Legendre transform is the same quadratic
term,

```text
Pi_MS = F_MS.
```

The regression tests verify the free-energy decomposition, the fixed-ODF
finite-difference derivative, the pressure transform, and that the natural
iteration shifts ODFs toward larger length-weighted nematic order.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

For `epsilon = 4` on the reduced 32-point diagnostic grid, the cloud/shadow
root gives

```text
converged=True
iterations=5
max_abs_residual=4.58863169683e-10
isotropic_cloud_densities=0.370376887481,0.205764937489,0.0823059749957
nematic_shadow_densities=0.370376887485,0.205764937495,0.0823059750004
isotropic_meanfield_order_density=0.917992184125
shadow_meanfield_order_density=0.91799218416
fractionation_ratio=1.00000000001
```

## Interpretation

The Maier-Saupe term successfully creates an ordered self-consistent state, but
by itself it still closes to identical cloud and shadow compositions in this
test. This separates two effects that were easy to conflate:

```text
nonzero orientational order != nontrivial I-N coexistence / length fractionation.
```

## Boundary

The next mechanism must break this remaining degeneracy through a term that
changes the length-resolved thermodynamics between phases: Parsons-Lee or
scaled-particle finite-density corrections, phase-dependent stacking/solvent
terms, salt/counterion screening, or crowding free volume.
