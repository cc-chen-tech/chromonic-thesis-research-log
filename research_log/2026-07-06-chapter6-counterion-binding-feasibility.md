# Chapter 6 Counterion-Binding Feasibility

Date: 2026-07-06

## Question

The previous Chapter 6 target inversion found that the missing molecular channel
can be represented as a counterion-release entropy term

```text
Delta k_N = -nu_release log(c_ref / c_s)
```

with `nu_release = 0.0200058546863` counterions per monomer for the `1 mM ->
100 mM` salt window, and `0.013337...0.040012` counterions per monomer over
one to three salt decades.

The remaining question is whether this is physically small enough to be worth
deriving from counterion binding, instead of treating it as a fitted correction.

## Minimal binding closure

Use a narrow monovalent bound-counterion balance:

```text
nu_release = q_site (theta_I - theta_N)
```

where `q_site` is the number of charged/bindable sites per monomer, `theta_I`
is the isotropic bound fraction, and `theta_N` is the nematic bound fraction.
At fixed salt, a Langmuir-style occupancy map gives the implied binding
constant ratio

```text
K_N / K_I = [theta_N / (1 - theta_N)] / [theta_I / (1 - theta_I)].
```

This is not yet a microscopic electrostatic model. It is a feasibility gate:
if the inferred `theta_I - theta_N` is large or impossible, counterion release
should be rejected before a full cloud/root calculation.

## Numerical result

The scan used the conservative diagnostic values

```text
q_site = 2
theta_I = 0.25
```

and produced:

```text
counterion_binding_feasibility
charged_sites_per_monomer=2
isotropic_bound_fraction=0.25
max_required_bound_fraction_drop_per_site=0.0200058546863
min_binding_constant_ratio=0.896074272347
all_feasible=True
salt_mM reference_salt_mM drop_per_site theta_N K_N/K_I residual
1       10                0.0200058547 0.2299941453 0.8960742723 4.16e-17
1       100               0.0100029273 0.2399970727 0.9473532168 -9.71e-17
1       1000              0.0066686182 0.2433313818 0.9647474835 -8.33e-17
```

Thus the Chapter 6 molecular-channel gap can be explained by only a
`0.0067...0.0200` decrease in bound counterion occupancy per site for this
two-site normalization. Equivalently, the required nematic binding constant is
only about `0.90...0.96` of the isotropic binding constant across the tested
salt windows.

## Interpretation

This is now a plausible small-parameter target:

- It does not require order-one counterion release per monomer.
- It preserves the current `omega_N = 0.03` osmotic offset by construction.
- It supplies the missing molecular coefficient through the length-linear
  channel that actually controls Chapter 6 fractionation.
- It should be rejected only if a more explicit binding/electrostatic model
  cannot produce a few-percent occupancy shift between the isotropic cloud and
  nematic shadow.

The next theoretical step is to derive `theta_alpha(c_s, rho_alpha, S_alpha)`
from a real binding/electrostatic free energy and differentiate that free
energy through the existing `F -> mu_l, Pi` interface. A proper model must also
state whether released ions contribute only to the molecular channel or whether
they generate a coupled osmotic term that would disturb the fixed `omega_N`
budget.

## Literature boundary

The direction is consistent with recent chromonic work that keeps aggregation
and condensing-agent effects in an explicit free-energy description, for
example Mrad et al.'s aggregation model for LCLCs. It is also consistent with
the SSY salt/crowding experiments of Park et al., which interpret monovalent
salt as changing aggregate scission energy/contour length while also reducing
persistence length. The present calculation does not yet derive those effects;
it only converts the Chapter 6 coefficient target into a small counterion
occupancy target.

References:

- Mrad, Zhao, Espanol, Xu, and Calderer, "Aggregation Phenomena in Lyotropic
  Chromonic Liquid Crystals", arXiv:2110.15445 / J. Mol. Liq. 2023.
- Park, Kang, Tortora, Kumar, and Lavrentovich, "Condensation of
  Self-Assembled Lyotropic Chromonic Liquid Crystal Sunset Yellow in Aqueous
  Solutions Crowded with Polyethylene Glycol and Doped with Salt",
  Langmuir 2011.
