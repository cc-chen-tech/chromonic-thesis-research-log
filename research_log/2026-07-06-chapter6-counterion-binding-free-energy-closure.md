# Chapter 6 Counterion-Binding Free-Energy Closure

Date: 2026-07-06

## Question

The counterion-release target and binding-feasibility gate showed that the
Chapter 6 molecular-channel gap can be represented by only
`0.0133...0.0400` released counterions per monomer, or a
`0.0067...0.0200` per-site bound-fraction drop for a two-site normalization.

That is not yet a free-energy derivation.  A real binding model must also pay
the cost of reducing the nematic bound fraction.

## Minimal free-energy accounting

For a Langmuir binding site at fixed salt, the reduced grand potential is

```text
phi(theta) = ln(1 - theta).
```

If the nematic phase has fewer bound counterions than the isotropic phase, the
explicit site free-energy difference is therefore

```text
Delta phi_bind = q_site ln[(1 - theta_N) / (1 - theta_I)].
```

The release-entropy target remains

```text
Delta k_release = -nu_release ln(c_ref / c_s).
```

Thus the explicit counterion ledger is

```text
Delta k_counterion =
    Delta k_release
  + Delta phi_bind
  + Delta k_bonus,
```

where `Delta k_bonus` is the phase/order-dependent binding, electrostatic, or
packing contribution still required from a microscopic model.

## Numerical result

Using the same diagnostic values as the feasibility gate,

```text
q_site = 2
theta_I = 0.25
```

the scan gives:

```text
counterion_binding_free_energy_closure
max_langmuir_site_free_energy_difference=0.0526498235543
min_required_binding_bonus_per_released_counterion=-1.32744057718
max_required_binding_bonus_per_released_counterion=-1.31586039137
all_feasible=True

salt_mM reference_salt_mM Delta_phi_bind Delta_k_release net_without_bonus remaining_to_target bonus_per_released_counterion
1       10                0.0526498236  -0.0921303655  -0.0394805420    -0.0526498236     -1.3158603914
1       100               0.0264981570  -0.0921303655  -0.0656322085    -0.0264981570     -1.3245201185
1       1000              0.0177043889  -0.0921303655  -0.0744259767    -0.0177043889     -1.3274405772
```

## Interpretation

This changes the status of the counterion mechanism:

- The required release number is small, so the mechanism is not rejected by
  occupancy scale.
- Pure release entropy is not a closed microscopic derivation because explicit
  Langmuir binding produces an opposing positive free-energy cost.
- A viable theory must provide a nematic/order-dependent bonus of about
  `1.32 kBT` per released counterion, or an equivalent electrostatic/packing
  contribution, while keeping the osmotic channel near the existing
  `omega_N = 0.03` budget.

This is the next falsifiable target.  The following step should not be another
phenomenological amplitude scan; it should write a concrete
`theta_alpha(c_s, rho_alpha, S_alpha)` model and show whether its derivative
through the existing `F -> mu_l, Pi` interface predicts this `~1.32 kBT`
bonus without overproducing osmotic pressure.
