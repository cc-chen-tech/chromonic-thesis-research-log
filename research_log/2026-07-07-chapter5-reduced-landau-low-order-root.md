# Chapter 5 Reduced-Landau Low-Order I-N Root

## Purpose

The single-phase fixed-amplitude Landau reduction now gives a local nematic
state without relying on a density-parametrized branch fit. This note feeds
that state into the existing low-order I-N common-tangent projection.

This is the first handoff:

```text
fixed P2 amplitude A
  -> reduced Landau state (c0,c2,c4,c6,beta lambda_1,epsilon)
  -> isotropic/nematic single-phase free energies
  -> low-order I-N projection root
  -> required length-selective channel k_N
```

## Command

```bash
PYTHONPATH=src:. python scripts/check_chapter5_reduced_landau_low_order_root.py
```

## Output

```text
chapter5_reduced_landau_low_order_root
residual_kind=reduced_landau_low_order_projection_root
target_fixed_amplitude=0.0027
reduced_distance=0.00986565359749
d_rho=3.84537206232
reduced_point_residual=3.06421554797e-14
low_order_converged=True
aggregate_density=1.81336233353
required_nematic_linear_shift=3.58378053516e-06
pressure_residual=-2.6645352591e-15
global_molecule_residual=0
projected_mu_gap=5.40981403143e-14
full_length_mu_gap=5.69676548772e-14
fractionation_ratio=1.00000914176
```

## Interpretation

The reduced-Landau state is now a usable I-N seed. The low-order common-tangent
projection closes pressure, global molecule density, and the length-resolved
chemical-potential gap at this near-critical point.

The important limitation remains explicit: closure still requires

```text
k_N = 3.58378053516e-06
```

as a nematic length-selective molecular channel. So this does not finish the
physical theory of the binodal. It moves the mathematical handoff forward:

```text
local H(theta), lambda_1 closure
  -> local I-N projection closure
  -> missing microscopic mechanism for k_N.
```

The next step is to replace the required `k_N l` term by a derivative-consistent
solvent/counterion/crowding/free-volume contribution and then rerun the same
root without treating `k_N` as an externally fitted channel.
