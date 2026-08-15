# Screened Free-Energy Model Interface

## Question

The direct two-scale response fit identified two functions:

```text
k_N(lambda_D)
omega_N(lambda_D)
```

Those are the actual Chapter 5 coexistence inputs, but the previous diagnostic
still left them as fitted coefficient arrays. This step turns the fit into an
explicit free-energy model object that later microscopic solvent, counterion,
or crowding theory can replace.

## Model

The nematic excess contribution is represented as

```text
F_extra,N(lambda_D) =
    k_N(lambda_D) rho_molecule,N + omega_N(lambda_D)
```

with

```text
b_short = exp(-a_short / lambda_D)
b_long  = exp(-a_long  / lambda_D)

k_N(lambda_D) =
    k_0 + k_short b_short + k_long b_long

omega_N(lambda_D) =
    omega_0 + omega_short b_short + omega_long b_long
```

In the existing Chapter 5 thermodynamic interface, the `k_N` term shifts
length-resolved chemical potentials by `k_N l` and contributes no linear-term
pressure shift after the Legendre transform. The `omega_N` term shifts the
free-energy density directly and therefore shifts pressure by `-omega_N`
without changing the length-resolved chemical potentials.

## Numerical target

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_two_scale_screened_free_energy_response.py
```

The fitted model is

```text
k_N(lambda_D)=0.00419916406282
    +(-0.0112900762695) b_short
    +(-0.00696414537084) b_long

omega_N(lambda_D)=0.00853602053886
    +(0.000526289741419) b_short
    +(0.000324635385886) b_long
```

with

```text
a_short = 1.37369573512 nm
a_long  = 10.7241363203 nm
max_molecular_excess_error = 9.41062788459e-10
max_osmotic_offset_error   = 4.38678763454e-11
max_cloud_residual         = 9.32152487289e-10
```

## Interpretation

The fitted sign target is now explicit:

- both screened molecular amplitudes are negative;
- both screened osmotic amplitudes are positive;
- the molecular channel primarily controls the length-linear chemical-potential
  correction;
- the osmotic channel controls pressure without changing the length-resolved
  chemical-potential vector.

This gives a concrete theory target: derive a short-range and a long-range
screened mechanism whose signs match these two response channels. Plausible
assignments are short-range stacking/effective-diameter modification for
`k_N`, and longer-range counterion, solvent, or crowding osmotic free energy
for `omega_N`.

## Boundary

This is not yet a microscopic derivation. It is the minimal free-energy-level
interface that a microscopic derivation must replace: instead of fitting
`k_0,k_short,k_long,omega_0,omega_short,omega_long`, a solved solvent/salt model
should predict them and then rerun the same cloud-point residual test.
