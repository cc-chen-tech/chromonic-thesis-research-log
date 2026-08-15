# Chapter 5 Length-Cutoff Refinement

## Purpose

The interior-binodal angular discretization is stable, but the earlier result
retained only three aggregate lengths. A length-cutoff check needs a parent law
that remains meaningful when `Lmax` changes. Padding the old three-bin parent
with arbitrary small values would not define one physical sequence.

## Parent Law

Use the truncated equilibrium-polymerization form

```text
p_l^(Lmax) proportional to q^(l-1),
q = 1/3,
l = 1,...,Lmax.
```

The infinite-cutoff geometric distribution has mean length

```text
<l> = 1/(1-q) = 1.5.
```

Each new cutoff is initialized from the preceding cloud-shadow root, with the
new longest shadow density seeded at the previous longest density. The root
then re-minimizes all length-dependent ODFs and solves every chemical-potential
equality plus pressure equality.

## Result

```text
Lmax  rho_cloud  rho_shadow  <l>_N/<l>_I  p_N(Lmax)
3     1.600851   1.759982    1.625063      0.490019
4     1.319350   1.336219    1.964237      0.400716
5     1.170189   1.088672    2.294127      0.327727
6     1.081406   0.929100    2.607509      0.268485
```

Every finite root converges, with maximum thermodynamic residual below
`1.89e-4`, but the sequence itself does not converge:

```text
max fractionation-ratio spread = 0.982447.
```

The newly admitted longest aggregate remains a macroscopic part of the
nematic shadow at every cutoff. The executable classification is

```text
length_cutoff_not_converged_long_tail_dominant.
```

## Tail Normalizability Criterion

Chemical-potential equality implies an asymptotic shadow form

```text
rho_l^N approximately q^l exp(kappa l) times subexponential factors,
```

where `kappa` is the large-`l` slope of
`log(rho_l^N/rho_l^I)`. The exponential tail is normalizable only if

```text
log q + kappa < 0.
```

Fitting the last three retained lengths gives

```text
Lmax  kappa     log(q)+kappa  effective adjacent ratio
3     1.45566   0.35704       1.42910
4     1.53476   0.43615       1.54674
5     1.47919   0.38058       1.46313
6     1.40862   0.31001       1.36343
```

All margins are positive. Under this exponential-tail diagnostic, the pure
Onsager shadow is non-normalizable as `Lmax -> infinity`; the observed cutoff
drift is therefore a runaway tail rather than merely slow convergence.

## Interpretation

This is not a Newton or ODF convergence failure. It is a model-level long-tail
sensitivity. Even though the geometric parent assigns exponentially small
weight to large `l`, the nematic excluded-volume advantage grows strongly with
length and overcomes that parent suppression in the shadow phase.

The finite-`Lmax` theory therefore suggests one of two possibilities:

1. the infinite-length coexistence problem requires an explicit asymptotic
   treatment of the shadow tail rather than direct truncation; or
2. additional physics must regularize long aggregates, for example finite
   persistence length, end/defect costs, electrostatic diameter growth,
   branching, or a length-dependent stacking penalty.

Until that mechanism is specified, the three-length phase diagram is a useful
truncated demonstration but not the converged infinite-length Chapter 5
prediction.

## Reproduction

```text
PYTHONPATH=src:. python scripts/check_chapter5_length_cutoff_refinement.py
```

The script reports

```text
check=passed
```

because the expected result is the diagnosed nonconvergence, not artificial
agreement between cutoffs.
