# Chapter 5 Rigid-Limit WLC Fractionation Design

## Objective

Insert the singular high-persistence binodal scalings into the exact
finite-amplitude fractionation law and derive the asymptotic mean-length ratio,
relative tail exponent, and short/long crossover length.

## Asymptotic inputs

The established boundary-layer solution gives

```text
rho_I -> rho_I*,
r_I -> r_I*,
<l>_I -> m_I*,
<l>_N ~ M l_p^(1/2),
delta_N=-t_N ~ M^(-1)l_p^(-1/2),
alpha_N ~ A l_p^(4/5).
```

Here `alpha_N` is the polar localization parameter and the dominant nematic
tail is

```text
rho_l^N ~ q(2/alpha_N)exp(-delta_N l),
q=exp(-beta J).
```

The limiting isotropic tail is

```text
rho_l^I=q(r_I*)^l.
```

## Derived fractionation laws

The mean-length ratio is

```text
<l>_N/<l>_I
 ~ (M/m_I*)l_p^(1/2).                              (1)
```

Define

```text
Lambda_I=-log r_I*>0.
```

The relative tail exponent from the exact coexistence law becomes

```text
t_N-t_I
 =Lambda_I-M^(-1)l_p^(-1/2)+o(l_p^(-1/2)).        (2)
```

Thus long-chain enrichment remains positive and tends to the finite constant
`Lambda_I`, even though the absolute nematic tail gap closes.

Using the dominant-overlap prefactor,

```text
rho_l^N/rho_l^I
 ~(2/alpha_N)exp[(t_N-t_I)l].                      (3)
```

The crossover `rho_l^N/rho_l^I=1` therefore lies at

```text
l_x
 =log(alpha_N/2)/(t_N-t_I)
 ~[4/(5Lambda_I)]log l_p+O(1).                    (4)
```

Combining (1) and (4),

```text
l_x/<l>_N=O(log l_p/l_p^(1/2))->0.                (5)
```

This is the rigid-limit fractionation mechanism: the N distribution becomes
parametrically long while the crossover separating depleted and enriched
classes moves only logarithmically.

## Binding-energy dependence

The common stacking factor `q` cancels directly in equation (3), as it does in
the exact finite-amplitude ratio.  It enters indirectly through the limiting
isotropic solution, pressure, and amplitudes `M` and `A`.  Therefore `J`
changes the prefactor in (1), the limiting enrichment exponent `Lambda_I`, and
the logarithmic coefficient in (4), but it does not add a separate direct
phase preference.

## Interfaces

Create `src/chromonic/chapter5_wlc_rigid_fractionation.py` with:

```text
Chapter5WLCRigidFractionationScaling
evaluate_chapter5_wlc_rigid_fractionation_scaling(...)
```

The result records equations (1)-(5), including the finite-gap and leading
crossover predictions.

## Verification gates

1. Increasing `l_p` by a factor of 100 multiplies the mean-length ratio by 10.
2. The correction of the relative tail exponent to `Lambda_I` decreases by a
   factor of 10.
3. The leading crossover is affine in `log l_p` with coefficient
   `4/(5Lambda_I)`.
4. `l_x/<l>_N` decreases to zero.
5. Newly generated degree-28, `Lmax=160` endpoints at `l_p=10,30,100` have
   normalizable tails, positive relative tail exponents, and crossover growth
   much slower than mean-N growth.

## Claim boundary

The crossover formula uses the leading dominant-eigenvector overlap and is an
asymptotic law, not an exact finite-persistence identity.  Existing
modal-cutoff convergence limits still apply at large `l_p`.
