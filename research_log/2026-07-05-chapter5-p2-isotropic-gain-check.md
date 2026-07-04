# Chapter 5 P2 Isotropic-Gain Check

## Question

The previous note derived the definition-consistent `P_2` linear-instability
condition for the single-phase Chapter 5 Onsager residual:

```text
d rho pi m_2 / 16 = 1
```

This step turns that condition into a small numerical diagnostic on the
isotropic branch.

## Implemented Diagnostic

The helper `diagnose_chapter5_p2_isotropic_branch` solves the scalar isotropic
branch equation:

```text
0 = -beta J + d rho (pi / 4) m_1(alpha)^2 + log S_0(alpha)
```

where:

```text
S_n(alpha) = sum_l l^n exp[-alpha l]
m_n(alpha) = S_n(alpha) / S_0(alpha)
H_0 = (pi / 4) m_1
beta lambda_1 = alpha - 2 d rho H_0
```

It then reports:

```text
p2_gain = d rho pi m_2 / 16
is_p2_unstable = p2_gain > 1
```

This does not solve the nonlinear nematic state. It only identifies whether
the isotropic branch is linearly unstable to the nematic `P_2` channel.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_p2_isotropic_gain.py
```

## Current Output

For `beta = 1`, `J = 1.4`, and `Lmax = 12`:

```text
d_rho  alpha          beta_lambda_1  H0        m1        m2        p2_gain  unstable
0.1    0.395684176662 -0.0685239008  2.32104   2.95524   13.76785  0.27033  False
0.4    0.661486207956 -0.6342247469  1.61964   2.06219   6.40502   0.50305  False
0.8    0.901331846473 -1.2140176378  1.32209   1.68334   3.98162   0.62543  False
4.0    2.45181009064  -4.4236066198  0.85943   1.09426   1.30054   1.02144  True
```

## Interpretation

The check exposes a useful coupling that was not visible in the bare-kernel
calculation:

```text
increasing d rho directly increases the P2 gain,
but it also shifts alpha and shortens the isotropic length distribution,
which decreases m_2.
```

So the stability boundary is not a trivial linear scan in `d rho`. The product
`d rho * m_2(alpha)` is the real control quantity on the isotropic branch.

This is exactly the kind of mechanism the thesis leaves unresolved: the
nematic transition depends on both excluded-volume strength and the
self-consistent aggregate length distribution.

## Next Step

The next P1 step should find the critical `d rho` value for fixed
`beta, J, Lmax` by solving:

```text
d rho pi m_2(alpha(d rho)) / 16 = 1
```

After that, the nonlinear `H(mu), lambda_1` solver has a concrete benchmark:
it should lose isotropic stability near the same critical scale.
