# Unified Order-Coupled Langmuir Site Free Energy

## Question

The previous step found that the Chapter 5 cloud-shadow pressure mismatch can
be closed by a small order-coupled Langmuir reservoir,

```text
ln K_alpha = ln K0 + epsilon_res S_alpha.
```

This note asks whether that binding law can be written as a variational
free-energy term instead of an external multiplier.

## Site Free Energy

Use a single reservoir site with occupancy `x` at activity `a` and phase order
parameter `S`:

```text
phi_site(x; a, S)
  = x log x + (1 - x) log(1 - x)
    - x log(K0 a) - epsilon_res S x.
```

The stationarity equation is

```text
d phi_site / dx
  = log[x / (1 - x)] - log(K0 a) - epsilon_res S
  = 0,
```

so

```text
x*(a, S) = K0 a exp(epsilon_res S)
          / [1 + K0 a exp(epsilon_res S)].
```

The minimized site grand potential is

```text
phi_site(x*) = -log[1 + K0 a exp(epsilon_res S)].
```

Thus the phase-dependent binding constant is not inserted by hand:

```text
K(S) = K0 exp(epsilon_res S).
```

## Chapter 5 Target

For the representative cloud-shadow target:

```text
target offset = 0.00122208136345
low activity = 1
high activity = 100
K_I = 0.01
S_I = 0
S_N = 0.8
Gamma = 1
```

the required coupling is

```text
epsilon_res = 0.00311502250948.
```

The site-free-energy derivation gives:

```text
isotropic high-activity occupancy = 0.5
nematic high-activity occupancy ~= 0.500623004347
max stationarity residual = 0
reconstructed high-activity offset = 0.00122208136345
high-activity pressure shift = -0.00122208136345
```

## Interpretation

This closes the gap between the empirical binding multiplier and a
free-energy-level reservoir term.  It still does not identify the microscopic
origin of `epsilon_res`: counterion affinity, solvent structuring, depletion,
or crowding free volume could each contribute.  The next physical derivation
must compute the small positive `epsilon_res` from one of those mechanisms,
while keeping the leading effect pressure-only rather than length-linear.

## Reproduction

```bash
PYTHONPATH=src python3 scripts/check_unified_order_coupled_langmuir_reservoir.py
PYTHONPATH=src python3 -m pytest \
  tests/test_unified_free_energy.py::test_unified_order_coupled_langmuir_site_free_energy_derives_reservoir_offset
```
