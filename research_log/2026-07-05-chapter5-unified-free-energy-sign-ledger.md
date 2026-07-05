# Chapter 5 Unified Free-Energy Sign Ledger

## Question

The low-order I-N coexistence residual showed that the current Chapter 5
nematic branch needs a positive length-proportional correction:

```text
mu_l^N - mu_l^I + k l = 0
k = 6.61668225711e-4
```

Equivalently, the missing physical term must raise the nematic aggregate
chemical potential of longer aggregates by approximately `+k l` under the
current residual convention.

The Parsons-Lee density-derivative scaffold gave the opposite sign. This note
therefore records the sign convention before adding more physical terms.

## Current Residual Convention

The current coexistence residual uses:

```text
R_l = mu_l^N - mu_l^I + correction_l
```

and the finite Chapter 5 phase state computes:

```text
mu_l = log n_l + beta J - internal_log_factor_l
```

For the Chapter 5 branch diagnostic,

```text
internal_log_factor_l = log Z_l[H] + d rho H_excl^2
```

so an increase in `internal_log_factor_l` lowers `mu_l`. A correction that is
implemented as a positive log factor favors that length in the nematic phase;
a correction that is implemented as a positive chemical-potential shift
penalizes that length.

The measured uncorrected residual is approximately:

```text
mu_l^N - mu_l^I ~= -k l
```

Therefore closing the low-order residual requires one of:

```text
add +k l to mu_l^N
remove +k l from internal_log_factor_l^N
add -k l to mu_l^I
```

The first interpretation is the cleanest current target:

```text
missing nematic excess penalty = +k l
```

## Unified Free Energy

A consistent model should be written as:

```text
F =
  F_stack
  + F_mix
  + F_orient
  + F_excluded
  + F_meanfield
  + F_solvent
```

with phase-resolved aggregate variables:

```text
n_l^alpha
f_l^alpha(Omega)
alpha in {I, N}
```

The corresponding aggregate chemical potential has the schematic form:

```text
mu_l^alpha =
  beta J
  + log n_l^alpha
  + mu_orient,l^alpha
  + mu_excluded,l^alpha
  + mu_meanfield,l^alpha
  + mu_solvent,l^alpha
```

The coexistence target is:

```text
mu_l^N = mu_l^I for all l
P_N = P_I
global molecule conservation
```

The current low-order scaffold is a projection of the first condition onto
`span{1, l}`.

## Sign Table

The relevant signs under the current residual convention are:

```text
mixing entropy:
    log n_l^N - log n_l^I
    sign depends on phase densities and fractionation

stacking:
    beta J cancels if J is identical in both phases

orientational entropy:
    generally raises nematic free energy for strongly aligned distributions
    can penalize longer aggregates because longer aggregates align more strongly

Onsager excluded-volume branch log factor:
    appears as -internal_log_factor_l in mu_l
    current reduced diagnostic gives a negative contribution to mu_l^N
    this favors nematic long aggregates rather than supplying the required +k l

uniform Parsons-Lee scale G(phi):
    changes the branch weakly at the fitted phi
    does not by itself supply the missing +k l chemical-potential term

Parsons-Lee density derivative:
    F_Onsager G'(phi) dphi/dn_l
    with current reduced F_Onsager < 0 gives a negative linear coefficient
    measured coefficient: -9.74015947514e-5
    target coefficient: +6.61668225711e-4

Maier-Saupe-like attraction:
    if written as -epsilon l S^2 or -epsilon l^2 S^2,
    lowers mu_l^N for longer aligned aggregates
    likely worsens the current missing +k l penalty unless paired with another term

solvent/counterion/crowding penalty:
    can naturally give +a l, +a surface(l), or screened/saturating positive terms
    strongest candidate for the measured positive nematic excess penalty

phase-dependent stacking or effective J:
    if J_eff^N > J_eff^I by Delta J, contributes +beta Delta J per aggregate
    if the penalty scales with molecules rather than aggregates, it can give +beta Delta j l
```

## Consequence

The measured `+k l` target is not just a numerical artifact. It has a clear
interpretation under the current residual convention:

```text
the nematic phase needs an additional long-aggregate penalty,
or the isotropic phase needs a corresponding long-aggregate stabilization.
```

The standard Onsager/Parsons-Lee excluded-volume terms explored so far do not
produce this sign in the reduced Chapter 5 scaffold. They either favor longer
nematic aggregates or perturb the branch too weakly at the fitted scale.

## Next Implementation Target

The next code step should not be another global excluded-volume rescaling. It
should introduce one explicitly signed physical correction family and test it
against the measured target:

```text
solvent/counterion/crowding:
    Delta mu_l^N = +a l
    or Delta mu_l^N = +a (1 - exp[-l / l_s])
    or Delta mu_l^N = +a surface(l)
```

The first acceptance test should check:

```text
sign: positive low-order linear coefficient
scale: close to k = 6.61668225711e-4
shape: small high-order residual or explicitly measured curvature
conservation: pressure and global molecule residual remain visible targets
```

Only after this sign-controlled term is tested should it be combined with
Maier-Saupe attraction or a more physical Parsons-Lee packing model.
