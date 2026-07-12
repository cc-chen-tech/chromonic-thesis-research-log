# Chapter 6 WLC Mean-Field Branch Stability

## Result

The two subcritical roots of the Onsager/Maier-Saupe pressure-amplitude
equation are not two stable nematic phases.  The lower root has positive
compressibility and is continuously connected to the Onsager branch.  The
upper root has negative compressibility and is mechanically unstable.  Their
coalescence is a genuine spinodal saddle node.

The stable root also supplies a closed nonzero-attraction prediction for the
mean length, tail gap, order defect, solvent expulsion, and physical monomer
chemical potential.

## Stability from Gibbs-Duhem

At fixed solvent reservoir chemical potential,

```text
dPi=rho dmu.
```

For the leading pressure amplitude

```text
P(R)=C R^(5/3)-(Uhat L_0^2/2)R^2,
```

the scaled inverse-compressibility coefficient is

```text
K_mu(R)=P'(R)/R
       =(5C/3)R^(-1/3)-Uhat L_0^2.                (1)
```

Therefore:

- `K_mu>0` on the lower root: locally stable;
- `K_mu<0` on the upper root: mechanically unstable;
- `K_mu=0` at the double root: marginal spinodal.

This conclusion follows from the thermodynamic derivative, not merely from
the visual shape of the pressure curve.

For the reference model, the root-resolved values are:

| `Uhat/Uhat_c` | lower `R` | lower `K_mu` | upper `R` | upper `K_mu` |
|---:|---:|---:|---:|---:|
| 0 | 6.24493 | 0.127210 | - | - |
| 0.5 | 7.82929 | 0.073526 | 251.358 | -0.007330 |
| 0.9 | 11.61696 | 0.023427 | 37.00928 | -0.009713 |
| 1.0 | 18.29863 | 0 | - | - |

The very large upper root at weak attraction is another indication that it is
not a regular continuation of the physical Onsager branch.

## Root-dependent WLC tail

For either formal root define

```text
A(R)=(dR sqrt(pi))^(2/3),
M(R)=sqrt[R A(R)/(2q)],
B(R)=piD^2L_0R/2,
q=exp(-beta J).
```

The leading annealed laws are

```text
rho_N~R l_p^(1/5),
<l>_N~M(R)l_p^(1/2)exp[B(R)l_p^(1/5)],
-tau_N~M(R)^(-1)l_p^(-1/2)exp[-B(R)l_p^(1/5)],
1-S_N~3/[2A(R)]l_p^(-4/5),
log rho_s,N~mu_s^R-aR l_p^(1/5).
```

At `Uhat=0`, these amplitudes reduce exactly to the previously derived
WLC-solvent rigid constants.  At nonzero attraction they must be recomputed
from the stable pressure root; retaining the `U=0` mean-length prefactor would
violate the dominant mass balance.

## Physical monomer chemical potential

In the Chapter 6 chemical-potential convention, the Onsager polar correction
is positive while the Maier-Saupe derivative is negative.  Including the tail
gap `delta=-tau_N`,

```text
mu_N=[2A(R)-Uhat L_0^2R]l_p^(-1/5)-delta
     +o(l_p^-1/5).                                 (2)
```

The coefficient remains positive on the stable branch up to the saddle node.
This explains why the finite-persistence isotropic coexistence density lies
above its limiting value and approaches it from above.

## Full nonlinear comparison

The checker

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_solvent_meanfield_crossover.py
```

re-solves the complete `U=0.02` WLC-solvent branch.  For subcritical points,
the finite root is compared with the stable lower amplitude:

| `l_p` | `Uhat/Uhat_c` | actual `rho_N` | actual/predicted density | actual `mu_N` | predicted `mu_N` | result |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.4283 | 27.5930 | 2.6617 | 1.7053 | 0.6443 | coexistence |
| 10 | 0.5651 | 19.3206 | 1.4938 | 1.0327 | 0.5923 | coexistence |
| 30 | 0.8770 | 16.8442 | 0.7649 | 0.5650 | 0.4936 | coexistence |
| 100 | 1.4195 | 16.8442 | no root | 0.2759 | no root | branch lost |

At `l_p=30`, close to but below the analytic saddle node, the leading monomer
chemical potential differs by about `14%` and has the correct positive sign.
The density retains a larger preasymptotic correction.  At `l_p=100` there is
no stable amplitude to compare against, and the full solver independently
loses the ordered coexistence branch with pressure residual `0.441`.

## Physical conclusion

The unified interaction picture is now sharper:

1. Onsager exclusion creates the stable low-amplitude WLC nematic branch.
2. Maier-Saupe attraction raises its density amplitude and reduces its
   positive inverse compressibility.
3. A formal high-density root appears, but it has negative compressibility and
   is not a stable competing nematic phase.
4. At `Uhat_c`, the stable and unstable roots annihilate at a spinodal.
5. Beyond that point the theory must select a different phase or leave the
   homogeneous-uniaxial boundary layer; continuing the lost root is not
   physically justified.

## Claim boundary

Established:

- local mechanical stability of the lower root and instability of the upper;
- marginality of the analytic saddle node;
- root-dependent mean-length, tail, order, solvent, and monomer-potential
  asymptotics;
- agreement in sign and improving magnitude between the stable-branch monomer
  prediction and finite nonlinear roots.

Not established:

- the identity of the phase replacing the branch beyond the saddle node;
- interfacial barriers or nucleation kinetics;
- all subleading density and order corrections near the critical scaled
  attraction;
- finite-packing, electrostatic, biaxial, spatially modulated, or fluctuation
  effects.
