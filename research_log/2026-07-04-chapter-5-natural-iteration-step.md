# Chapter 5 One-Step Onsager Natural Iteration

## Question

After building the axisymmetric ODF grid and the Onsager excluded-volume kernel,
the next unresolved Chapter 5.4.5 question is how to solve the self-consistent
equation for `H(theta)`. This note records the first numerical step toward that
solver: one damped natural-iteration update for a one-species ODF.

## Functional

For this baseline, use the dimensionless one-species Onsager ODF functional:

```text
F[f] = integral f(mu) log f(mu) dmu
     + c integral f(mu) K[f](mu) dmu
```

where `K[f]` is the axisymmetric excluded-volume field already tested in the
previous log entry. The Euler-Lagrange fixed-point form is:

```text
f_new(mu) proportional to exp[-2 c K[f_old](mu)]
```

A damping parameter mixes the old ODF and the candidate update before
renormalization.

## Checks

The automated tests verify:

- the isotropic ODF remains a fixed point,
- the updated ODF remains positive and normalized,
- for the tested aligned seed, a damped step does not increase the discretized
  Onsager free energy.

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
one_step_natural_iteration  concentration=4.000  damping=0.250
case    nematic_order_S   onsager_free_energy
before  0.711563068138    3.301516421760
after   0.688563142725    3.282257834673
```

## Interpretation

This is not yet the full thesis system with length-dependent `f_l(theta)`,
`lambda_1`, and coupled `H(theta)`. It is the first executable fixed-point
building block:

```text
ODF -> Onsager field K[f] -> Boltzmann update -> normalized ODF
```

The next step is to iterate this update to convergence and record residuals,
free-energy history, and order-parameter history before coupling it to the
Chapter 3 length distribution.
