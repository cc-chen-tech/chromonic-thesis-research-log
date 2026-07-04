# Chapter 5 Critical P2 Threshold

## Question

The previous isotropic-gain diagnostic evaluates:

```text
p2_gain = d rho pi m_2(alpha(d rho)) / 16
```

for a chosen `d rho`. This step solves the actual threshold equation:

```text
p2_gain = 1
```

for fixed `beta`, `J`, and `Lmax`.

## Implemented Solver

The helper `solve_chapter5_critical_p2_d_rho` brackets and bisects the scalar
condition:

```text
diagnose_chapter5_p2_isotropic_branch(...).p2_gain - 1 = 0
```

Each trial `d rho` solves the isotropic branch first:

```text
0 = -beta J + d rho (pi / 4) m_1(alpha)^2 + log S_0(alpha)
```

so this is not a bare-kernel threshold. It includes the self-consistent shift
of the isotropic aggregate length distribution.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_p2_isotropic_gain.py
```

## Current Critical Point

For:

```text
beta = 1
J = 1.4
Lmax = 12
```

the critical point is:

```text
d_rho = 3.80780557159
alpha = 2.35249502657
beta_lambda_1 = -4.25762243527
H0 = 0.86796940358
m1 = 1.10513296826
m2 = 1.33750478673
p2_gain = 1
```

The same script confirms the bracketing behavior:

```text
d_rho = 0.8  -> p2_gain = 0.625430722725, stable
d_rho = 4.0  -> p2_gain = 1.02144036262, unstable
```

## Interpretation

This gives the first concrete benchmark for the nonlinear Chapter 5 solver.
If a future nonlinear `H(mu), lambda_1` solve is initialized near the isotropic
branch, it should not produce a stable nematic solution well below this
critical excluded-volume scale. Near and above this scale, the `P_2` mode is
linearly amplified and the nonlinear solver should have a physically grounded
route toward nematic ordering.

The result also makes the aggregate-length mechanism explicit:

```text
d rho increases the angular excluded-volume drive,
but it also changes alpha and the length moments.
```

The threshold is therefore controlled by `d rho * m_2(alpha(d rho))`, not by
`d rho` alone.

## Next Step

Use this critical point as the first regression target for the nonlinear
single-phase Chapter 5 residual:

```text
below d_rho_crit: isotropic solution remains P2-stable
above d_rho_crit: a small P2 perturbation should grow under the linearized update
```

That should be tested before claiming a full nonlinear nematic branch.
