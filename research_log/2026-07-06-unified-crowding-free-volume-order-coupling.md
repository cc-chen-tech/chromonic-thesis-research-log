# Unified Crowding Free-Volume Order Coupling

## Question

The order-coupled Langmuir reservoir now has a site-free-energy derivation, but
the coefficient `epsilon_res` is still abstract.  This note asks whether a
specific crowding/free-volume mechanism can supply the required sign and scale.

## Mechanism

Let occupied reservoir sites release an order-dependent free volume in a
crowded background.  If the dimensionless crowder osmotic pressure is
`beta Pi_c`, and the released free volume per site is

```text
Delta v_free(S) = Delta v0 + Delta v1 S,
```

then the occupancy free energy contains the bonus

```text
- beta Pi_c Delta v_free(S) x.
```

Comparing with the order-coupled site free energy,

```text
x log x + (1-x) log(1-x) - x log(K0 a) - epsilon_res S x,
```

gives

```text
epsilon_res = beta Pi_c Delta v1.
```

## Representative Chapter 5 Target

For the current cloud-shadow reservoir target:

```text
epsilon_res = 0.00311502250948
S_N - S_I = 0.8
```

using a representative dimensionless crowding osmotic pressure
`beta Pi_c = 0.25` gives

```text
Delta v1 = 0.012460090038
Delta v_free,N - Delta v_free,I = 0.00996807203036
nematic-isotropic binding bonus = 0.00249201800759
```

This bonus reproduces the same Langmuir binding multiplier and therefore the
same Chapter 5 cloud offset:

```text
omega_cloud = 0.00122208136345
```

## Interpretation

This is a concrete microscopic-shaped mechanism: nematic order makes reservoir
site occupancy slightly more favorable because the occupied state releases a
small amount of free volume under crowding pressure.  The required anisotropy
is small.  For `beta Pi_c = 0.25`, the free-volume difference between the
nematic and isotropic phases is only about `0.01` in the chosen site-volume
units.

The remaining physical task is to estimate `beta Pi_c` and `Delta v1` from a
specific crowder, solvent shell, counterion atmosphere, or depletion geometry.
This mechanism is pressure-only at the current level because it changes the
reservoir grand potential rather than adding a length-linear aggregate
chemical-potential term.

## Reproduction

```bash
PYTHONPATH=src python3 scripts/check_unified_order_coupled_langmuir_reservoir.py
PYTHONPATH=src python3 -m pytest \
  tests/test_unified_free_energy.py::test_unified_crowding_free_volume_derives_required_order_coupling
```
