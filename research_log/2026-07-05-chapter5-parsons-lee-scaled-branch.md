# Chapter 5 Parsons-Lee Scaled Branch Check

## Question

The previous Parsons-Lee diagnostic matched the low-order length-penalty target
by projecting a quadratic chemical-potential shape. That was still a
post-processing correction. This note checks the next stricter question:

```text
what happens when the same Parsons-Lee scale enters the Chapter 5
self-consistent ODF/free-energy closure itself?
```

## Method

Use the matched finite-density scale from the length-penalty diagnostic:

```text
phi = 4.07160550822e-05
G(phi) = 1.00005089756
```

and solve the Chapter 5 single-phase branch with

```text
d_rho_eff = G(phi) d_rho
```

inside the residual, orientational partition factors, and reduced free-energy
diagnostic. This is closer to a modified Parsons-Lee Onsager closure than the
previous projection-only correction, but it still is not the full functional
derivative of a density-dependent Parsons-Lee free energy.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_parsons_lee_scaled_branch.py
```

## Current Output

```text
chapter5_parsons_lee_scaled_branch
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
packing_fraction=4.07160550822e-05
excluded_volume_scale=1.00005089756
effective_d_rho=4.5695992555
target_linear_shift=0.000661668225711
baseline_converged=True
scaled_converged=True

case	iso_mean_l	nem_mean_l	nem_p2	delta_F	nem_excluded_term
baseline	1.06776816488	1.07065755476	0.0500955293573	0.0159900938088	-4.09040219548
scaled	1.06775887667	1.07064968316	0.0501092946187	0.0160014988256	-4.09053700695

difference
iso_mean_l=-9.28820613777e-06
nem_mean_l=-7.87159142424e-06
nem_p2=1.37652614016e-05
delta_F=1.14050168118e-05
nem_excluded_term=-0.000134811464049
```

## Interpretation

The scaled Chapter 5 branch converges, so the modified excluded-volume scale is
now actually wired through the ODF/free-energy closure. But the fitted scale is
very close to one:

```text
G(phi) - 1 = 5.089756e-5
```

so its direct branch effect is small. This separates two mechanisms:

```text
projection-matched quadratic chemical potential:
    can match the required low-order k l scale

uniform Parsons-Lee scaling of the Onsager closure:
    changes the branch only weakly at the fitted phi
```

Therefore the remaining task is not just "multiply d_rho by G(phi)". The next
theory step is to derive the actual finite-density chemical potential from a
Parsons-Lee-corrected free energy, including the density derivative of
`G(phi)` and how `phi` depends on aggregate length, phase density, and ODF.

## Next Step

Derive and implement a true modified Parsons-Lee contribution:

```text
F_excluded = G(phi) F_Onsager
mu_l receives:
    G(phi) dF_Onsager / dn_l
    + F_Onsager G'(phi) dphi / dn_l
```

The second term is the likely missing piece for converting a global
excluded-volume scale into a length-resolved coexistence correction.
