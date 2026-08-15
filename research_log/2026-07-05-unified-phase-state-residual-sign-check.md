# Unified Terms in the Chapter 5 Phase-State Residual

## Question

The unified free-energy ledger now has fixed-ODF `mu_l` and pressure. The next
question is whether those terms can be inserted into the Chapter 5 two-phase
residual and what sign they produce on the tested low-order branch.

## Phase-State Wiring

The Chapter 5 phase-state interface now accepts:

```text
unified_excluded_volume_coefficient
unified_maier_saupe_strength
```

at the same `F -> mu, Pi` level as the other thermodynamic corrections.

For a phase diagnostic, the effective fixed-ODF terms are:

```text
F_ex = c h_excl^2 rho_m^2
mu_ex,l = 2 c h_excl^2 rho_m l
Pi_ex = c h_excl^2 rho_m^2

F_MS = -1/2 epsilon rho_m^2 S^2
mu_MS,l = - epsilon rho_m S^2 l
Pi_MS = -1/2 epsilon rho_m^2 S^2
```

## Sign Check

Using the first above-critical branch point:

```text
d_rho = 4.569366685906425
rho_I = rho_N = 2
phi_N = 0.5
iso_mean_length = 1.0677681648809494
nem_mean_length = 1.070657554756006
iso_p2 = -2.515349040166383e-15
nem_p2 = 0.05009552935725681
```

With the ideal low-order residual already closed by the reference linear shift:

```text
ideal pressure residual = 3.552713678800501e-15
```

Adding a Maier-Saupe strength `epsilon = 0.8` gives:

```text
pressure residual shift = -0.00460276810040483
linear chemical-potential residual shift = -0.00429901052858196
```

Adding a unified excluded-volume coefficient `c = 0.05` gives:

```text
pressure residual shift = 0.0010433118834463073
linear chemical-potential residual shift = 0.00045839169184010744
```

## Meaning

This derivative-level sign check supports the earlier warning. A positive
Maier-Saupe attraction favors longer aligned nematic aggregates and moves the
linear residual in the negative direction on this branch. It is therefore not a
direct replacement for the positive nematic length penalty used to close the
current reduced Chapter 5 residual.

The unified excluded-volume contribution has the positive sign, but at the
tested coefficient it is smaller than the molecular-osmotic target scale. The
next useful scan is not another total-free-energy comparison; it is a direct
scan of these fixed-ODF `mu_l` and `Pi` residual shifts over branch points and
coefficients.

## Boundary

This still uses fixed branch ODFs. A full binodal requires a phase root with
ODF relaxation, density/fraction variables, and stability checks under length
and angular refinement.
