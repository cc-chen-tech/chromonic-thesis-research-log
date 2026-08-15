# Chapter 5 Near-Critical Reservoir Potential

## Question

The near-critical reservoir stationarity replay used:

```text
x = z - gamma z(1-z).
```

This note checks whether that stationarity law can be written as the derivative
of a stable reservoir potential.

## Potential

Use:

```text
Phi(z; x) = 1/2 z^2
          - gamma (1/2 z^2 - 1/3 z^3)
          - x z.
```

Then:

```text
d Phi / d z   = z - gamma z(1-z) - x,
d2 Phi / dz2  = 1 - gamma + 2 gamma z.
```

So the stationarity replay is now a free-energy minimization condition, not
only a fitted response curve.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_reservoir_potential.py
```

## Output

```text
chapter5_near_critical_reservoir_potential
potential_name=Phi(z;x)
gamma=0.00330691995246
max_gradient_magnitude=5.55111512313e-17
min_curvature=0.996693080048
max_endpoint_energy_excess=0.0989956018049
stable=True

normalized_control  latent          potential          gradient             curvature       endpoint_energy_excess
0                   0               0                  0                    0.996693080048  0
0.166666666667      0.167126975206 -0.0139298207698    0                    0.997798431105  0.0139298207698
0.444444444444      0.445261265812 -0.0989956018049   -5.55111512313e-17    0.999637966775  0.0989956018049
1                   1              -0.500551153325     0                    1.00330691995   0
```

## Interpretation

The predicted `z` values are stable minima of the reservoir potential:

```text
max |dPhi/dz| = 5.55e-17
min d2Phi/dz2 = 0.9967 > 0
```

The interior points also sit below the lower endpoint energy by positive
amounts. The two endpoint cases have zero endpoint excess because the minimum
is exactly at the endpoint.

## Consequence

The near-critical pressure-active Chapter 5 closure can now be represented as:

```text
Phi(z; x)
  -> stable z(x)
  -> a_N(z), k_N(z), omega_N(z)
  -> F_extra,N
  -> F -> mu_l, Pi closure.
```

This is still a minimal phenomenological reservoir, but it is now a proper
free-energy object. The next physical step is to identify whether `z` can be
mapped to a solvent/counterion/crowding variable such as salt activity,
screening length, bound-counterion fraction, or crowding chemical potential.
