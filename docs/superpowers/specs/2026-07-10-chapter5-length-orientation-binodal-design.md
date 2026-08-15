# Chapter 5 Length-Orientation Binodal Design

## Purpose

Close the Chapter 5 I-N coexistence problem from one length- and
orientation-resolved free-energy density. The existing parent-binodal code is
retained as a fixed-ODF diagnostic, but it is not used as proof of a physical
common tangent because its ODF and internal length factors do not re-equilibrate
when the explicit phase densities change.

## Phase Functional

For retained lengths `l = 1, ..., L` and normalized half-range apolar ODFs

```text
integral_0^1 f_l(mu) dmu = 1,
```

define

```text
beta f[rho_l, f_l] =
    sum_l rho_l [log rho_l - 1 + beta J]
  + sum_l rho_l integral f_l log f_l dmu
  + d sum_l,m rho_l rho_m l m b_lm,

b_lm = integral integral
  f_l(mu) K(mu,nu) f_m(nu) dmu dnu.
```

The factor of two in the slender-cylinder excluded volume is already included:
`(1/2) rho_l rho_m [2 d l m |sin gamma|]` gives the final coefficient `d`.

Let

```text
rho_mol = sum_l l rho_l,
w_l = l rho_l / rho_mol,
H(mu) = sum_l w_l K[f_l](mu).
```

Then

```text
beta f_ex = d rho_mol^2 sum_l w_l integral f_l H dmu.
```

This representation reuses the existing length-dependent Onsager field in
`src/chromonic/odf.py`.

## Thermodynamic Derivatives

At fixed ODF, and at the optimized ODF by the envelope theorem,

```text
beta mu_l =
    log rho_l
  + beta J
  + integral f_l log f_l dmu
  + 2 d l rho_mol integral f_l H dmu,

beta Pi = sum_l rho_l beta mu_l - beta f
        = sum_l rho_l + beta f_ex.
```

The implementation must compute `f`, `mu_l`, and `Pi` from the same state
object. Density finite differences at fixed ODF must reproduce every
`mu_l`; pressure must satisfy both the Legendre transform and the analytic
formula above.

## ODF Stationarity

Variation with respect to normalized `f_l` gives

```text
f_l(mu) =
  exp[-2 d rho_mol l H(mu)]
  / integral exp[-2 d rho_mol l H(nu)] dnu.
```

This is exactly the thesis form. The phase state reports the candidate ODF,
row-wise residuals, and the maximum stationarity residual. The existing
`solve_length_dependent_onsager_odf` is the first solver backend.

## Cloud-Shadow Root

Use a normalized parent length shape `p_l^0`. The isotropic cloud phase has

```text
rho_l^I = rho_cloud p_l^0,
f_l^I = 1.
```

The nematic shadow has unknown positive densities `rho_l^N` and a stationary
length-dependent ODF. With the ODF solved internally for each trial shadow
density vector, the cloud-point unknowns are

```text
log rho_cloud,
log rho_1^N, ..., log rho_L^N.
```

The residuals are

```text
mu_l^I - mu_l^N = 0,  l = 1, ..., L,
Pi_I - Pi_N = 0.
```

The equation count is `L + 1`, matching the unknown count. The result reports
the cloud and shadow length distributions, mean lengths, fractionation ratio,
ODF order parameters, chemical-potential residuals, and pressure residual.

## Interior Binodal

After a nontrivial cloud point is obtained, continue into finite nematic volume
fraction `v`. For a fixed parent vector `rho_l^0`, solve

```text
mu_l^I - mu_l^N = 0,
Pi_I - Pi_N = 0,
rho_l^0 - (1-v) rho_l^I - v rho_l^N = 0.
```

The ODFs are minimized internally for each trial phase density vector. Unknowns
are the two log-density vectors and the phase-fraction logit, giving `2L + 1`
unknowns and equations.

## Error Handling

- Lengths and densities must be one-dimensional, finite, and strictly positive.
- ODF arrays must have shape `(L, M)` and are normalized row by row.
- `beta` must be positive; `d` must be nonnegative; `J` must be finite.
- A cloud or binodal root is converged only if chemical-potential, pressure,
  and ODF stationarity residuals all meet their stated tolerances.
- The identical-phase root is a regression limit, not evidence of nontrivial
  coexistence. A physical result must also have nonzero density, composition,
  or order-parameter contrast.

## Verification

1. Uniform ODFs recover `<|sin gamma|> = pi/4` within quadrature tolerance.
2. Finite differences of the free energy with respect to every `rho_l` match
   the analytic chemical potentials.
3. The Legendre-transform pressure matches `sum rho_l + f_ex`.
4. A converged length-dependent natural-iteration state has small variational
   ODF residual under the new phase functional.
5. Cloud-shadow residual tests reject the identical-phase solution as
   nontrivial coexistence and expose all length-resolved residuals.

## Scope

This design closes the pure Onsager Chapter 5 binodal first. Maier-Saupe,
solvent, salt, counterion, and crowding terms enter later as additive
free-energy contributions with their own derivative tests. They are not fitted
as pressure-only or chemical-potential-only corrections in the base solve.
