# Chapter 6 WLC-Solvent Mean-Field Crossover

## Result

The unified Maier-Saupe attraction is a relevant perturbation of the
high-persistence Onsager boundary layer.  The unique nontrivial joint scaling

```text
U=Uhat l_p^(-2/5)
```

reduces the leading coexistence pressure condition to a one-dimensional
amplitude equation with an analytic saddle node.  This explains why a weak
fixed attraction can preserve finite-`l_p` coexistence and nevertheless lose
the ordered branch as the rigid limit is approached.

## Distinguished scaling

The `U=0` WLC-solvent boundary layer has

```text
rho_N~R l_p^(1/5).
```

The Maier-Saupe pressure is

```text
Pi_MS=-U L_0^2 rho_N^2/2.
```

It is `O(1)` only when `U=Uhat l_p^(-2/5)`.  At fixed `U>0`, the scaled
strength `Uhat=U l_p^(2/5)` diverges.

The mean-field contribution to the polar curvature is smaller than the
Onsager curvature by `O(l_p^-4/5)` under this joint scaling, so the leading WLC
spectral localization and the solvent-renormalized isotropic state remain the
ones derived in the `U=0` calculation.

## Pressure amplitude and branch topology

Define

```text
C=d^(2/3)pi^(1/3)/sqrt(2),
d=D L_0^2.
```

The leading pressure equality is

```text
Pi_I*=C R^(5/3)-(Uhat L_0^2/2)R^2.                (1)
```

For positive `Uhat`, the right side has a maximum at

```text
R_turn=[5C/(3Uhat L_0^2)]^3.                      (2)
```

The exact scaled attraction at which the two roots merge is

```text
Uhat_c=(5C/(3L_0^2))[C/(6Pi_I*)]^(1/5).           (3)
```

Therefore:

- `Uhat=0` gives the Onsager density amplitude;
- `0<Uhat<Uhat_c` gives two positive pressure amplitudes;
- `Uhat=Uhat_c` gives one double root;
- `Uhat>Uhat_c` gives no root on this high-rigidity branch.

For fixed `U`, the leading branch-existence ceiling is

```text
l_p,c=(Uhat_c/U)^(5/2).                            (4)
```

This is a singular-limit scale, not an exact finite-grid failure location.

## Reference constants and roots

For `beta J=0`, `L_0=1`, `D=0.05`, `D_s=0.1`, and `mu_s^R=-4`,

```text
Pi_I*  = 2.97665097148,
Uhat_c = 0.0888977710249.
```

At fixed `U=0.02`, equation (4) gives

```text
l_p,c=41.6535662642.
```

The analytic pressure roots are:

| `Uhat/Uhat_c` | `R_turn` | maximum pressure | pressure roots | status |
|---:|---:|---:|---:|---|
| 0 | infinity | infinity | 6.24493 | Onsager limit |
| 0.5 | 146.389 | 95.2528 | 7.82929, 251.358 | two roots |
| 0.9 | 25.1010 | 5.04098 | 11.6170, 37.0093 | two roots |
| 1.0 | 18.2986 | 2.97665 | 18.2986 | saddle node |
| 1.1 | 13.7480 | 1.84827 | none | no pressure root |

The lower root is the one continuously connected to the Onsager branch.  This
leading pressure calculation alone does not assign global thermodynamic
stability to the upper root.

## Full nonlinear check

The authoritative command is

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_solvent_meanfield_crossover.py
```

It solves the full WLC-solvent functional at fixed `U=0.02`, degree 16, and
`Lmax=20,40,80`:

| `l_p` | `U l_p^0.4/Uhat_c` | `rho_I` | `rho_N` | `S_N` | `tau_N` | `|Delta Pi|` | result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.4283 | 23.6843 | 27.5930 | 0.5281 | -0.1336 | 1.67e-5 | coexistence |
| 10 | 0.5651 | 15.8129 | 19.3206 | 0.5806 | -0.1460 | 1.42e-5 | coexistence |
| 30 | 0.8770 | 10.6463 | 16.8442 | 0.7668 | -0.1076 | 2.64e-5 | coexistence |
| 100 | 1.4195 | 7.7077 | 16.8442 | 0.8814 | -0.0701 | 0.4409 | ordered branch lost |

All three subcritical finite roots satisfy the requested pressure tolerance
and have normalizable tails.  The supercritical endpoint retains a valid local
ordered state but its pressure residual remains large and the continuation
loses the ordered branch before finding coexistence.  This is the topology
predicted by equations (1)-(4).

## Physical interpretation

The result unifies the two thesis interactions without simply adding their
preferred trends:

- Onsager exclusion creates the polar WLC boundary layer and positive
  `R^(5/3)` pressure;
- Maier-Saupe attraction contributes negative `R^2` pressure;
- because the attraction grows faster with amplitude, it terminates the
  high-rigidity Onsager branch at a saddle node;
- finite flexibility delays this termination by reducing the effective scaled
  attraction `U l_p^(2/5)`.

Thus “more attraction gives more order” is not a complete phase-diagram rule.
At high rigidity, the same attraction can remove the pressure-matched I-N
branch rather than smoothly shift it.

## Claim boundary

Established:

- the distinguished `U l_p^(2/5)` control variable;
- the analytic pressure-amplitude equation, double-root threshold, and fixed-
  `U` persistence ceiling;
- numerical branch survival below and loss above the predicted threshold;
- a controlled leading-order bridge between Onsager and Maier-Saupe terms.

Not established:

- global stability of the upper amplitude root;
- subleading chemical-potential and stretched-tail corrections at nonzero
  scaled attraction;
- continuation onto any different fixed-`U` phase after the saddle node;
- finite-packing, electrostatic, biaxial, interfacial, or fluctuation effects.
