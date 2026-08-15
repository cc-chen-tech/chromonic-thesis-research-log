# Chapter 6 Counterion Order-Coupled Binding Closure

Date: 2026-07-06

## Question

The explicit counterion-binding free-energy ledger showed that release entropy
alone is not a closed microscopic mechanism.  Reducing the nematic bound
fraction has a positive Langmuir site cost, leaving a required bonus of about
`-1.32 kBT` per released counterion.

The next question is whether this bonus can be represented by a simple
order-coupled binding/electrostatic term rather than another fitted
coexistence amplitude.

## Minimal order-coupled model

Use one reduced coupling per released counterion:

```text
Delta k_bonus / nu_release = -epsilon_order (S_N - S_I).
```

This makes the required coupling at each salt window

```text
epsilon_order = -bonus_per_released_counterion / (S_N - S_I).
```

For the current diagnostic, use a representative nematic ordering gap

```text
S_I = 0
S_N = 0.8
S_N - S_I = 0.8.
```

## Numerical result

The resulting order-coupled diagnostic gives:

```text
counterion_order_coupled_binding_closure
isotropic_order_parameter=0
nematic_order_parameter=0.8
order_parameter_gap=0.8
candidate_order_coupling=1.65325878627
min_required_order_coupling=1.64482548921
max_required_order_coupling=1.65930072148
max_abs_coefficient_residual=0.000269944504883
closes_within_tolerance=True
```

Pointwise required couplings:

```text
salt_mM reference_salt_mM required_epsilon_order coefficient_residual
1       10                1.64482548921         -2.69944504883e-4
1       100               1.65565014813          3.82729902007e-5
1       1000              1.65930072148          6.44661748271e-5
```

## Interpretation

This is the first compact microscopic candidate for the Chapter 6
counterion-release mechanism:

- The required coupling is not order-one in aggregate length or density; it is
  a per-released-counterion order bonus of about `1.65 kBT` for an ordering gap
  `S_N - S_I = 0.8`.
- A single shared `epsilon_order` closes all three salt-window targets to
  `2.7e-4` coefficient residual, so the mechanism is not obviously overfit at
  this diagnostic level.
- The model still needs to be embedded into an actual
  `theta_alpha(c_s, rho_alpha, S_alpha)` free energy and differentiated through
  `F -> mu_l, Pi`; this diagnostic only proves that the required energy scale
  is plausible and quantitatively narrow.

The next step is to replace the diagnostic bonus by a real binding law, for
example

```text
theta_alpha = K_alpha c_s / (1 + K_alpha c_s),
ln K_alpha = ln K_0 + epsilon_order S_alpha + density/screening terms,
```

then compute the resulting molecular and osmotic derivatives without refitting
`epsilon_order` pointwise.
