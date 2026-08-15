# Chapter 5 Molecular-Excess Density/Fraction Family

## Question

The phase-dependent molecular excess term

```text
beta f_mol,N = k_N sum_l rho_l^N l
```

closes the tested equal-density length-resolved chemical-potential residual.
The remaining question is whether this also selects a unique I-N coexistence
phase fraction.

## Diagnostic

`diagnose_chapter5_molecular_excess_density_fraction_family()` fixes the
aggregate density and scans nematic phase fractions. For each fraction, it sets
the total molecular density by the lever rule and applies the nematic molecular
excess coefficient required by the unshifted length-resolved residual.

The resulting family has:

```text
Pi_N - Pi_I = 0
mu_l^N - mu_l^I = 0
lever rule residual = 0
```

for every scanned phase fraction.

## Interpretation

The molecular excess term solves the phase-state chemical-potential mismatch in
the current reduced branch, but it does not select the phase fraction because
its Legendre pressure contribution is zero. The phase-fraction degeneracy is
therefore not a numerical accident; it follows from the structure of
`f_mol = k_N rho_molecule`.

## Boundary

This is stronger than the earlier low-order projection result, but still short
of a binodal. To obtain an isolated I-N coexistence point, the next term must
make `k_alpha` depend on a physical state variable or add another
thermodynamically consistent contribution with nonzero pressure response.
