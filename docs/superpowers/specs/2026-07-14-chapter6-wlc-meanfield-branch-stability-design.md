# Chapter 6 WLC Mean-Field Branch Stability Design

## Objective

Resolve the two subcritical pressure amplitudes into a locally stable Onsager-
connected branch and a mechanically unstable upper branch, then derive the
nonzero-scaled-attraction corrections to monomer chemical potential, mean
length, and tail gap.

## Mechanical stability

At fixed solvent reservoir chemical potential, Gibbs-Duhem gives

```text
dPi=rho dmu.
```

For

```text
P(R)=C R^(5/3)-(Uhat L_0^2/2)R^2,
```

the scaled inverse-compressibility coefficient is

```text
K_mu(R)=P'(R)/R
       =(5C/3)R^(-1/3)-Uhat L_0^2.                (1)
```

The lower pressure root has `K_mu>0` and is locally stable.  The upper root
has `K_mu<0` and is mechanically unstable.  At the saddle node `K_mu=0`.
Therefore the upper pressure root is not a second stable nematic coexistence
branch.

## Root-dependent WLC amplitudes

For either formal pressure root, define

```text
A(R)=(dR sqrt(pi))^(2/3),
M(R)=sqrt[R A(R)/(2q)],
B(R)=pi D^2 L_0 R/2,
q=exp(-beta J).                                    (2)
```

The annealed tail then obeys

```text
<l>_N ~ M(R) l_p^(1/2) exp[B(R)l_p^(1/5)],
-tau_N ~ M(R)^(-1)l_p^(-1/2)exp[-B(R)l_p^(1/5)],  (3)
1-S_N ~ 3/[2A(R)] l_p^(-4/5).                     (4)
```

## Subleading physical monomer chemical potential

The Chapter 6 chemical-potential convention is opposite to the Chapter 5
positive polymerization-cost multiplier.  The Onsager polar zero-point term
contributes `+2A(R)l_p^-1/5`; the Maier-Saupe derivative contributes
`-Uhat L_0^2 R l_p^-1/5`.  Including the tail gap,

```text
mu_N=[2A(R)-Uhat L_0^2R]l_p^(-1/5)-delta
     +o(l_p^-1/5),                                 (5)
delta=-tau_N.
```

This positive leading coefficient on the stable branch explains why the
finite-persistence isotropic coexistence density approaches `rho_I*` from
above in the reference calculation.

## Verification gates

1. Lower and upper subcritical roots have positive and negative `K_mu`,
   respectively.
2. The saddle-node root has zero `K_mu` to numerical precision.
3. `Uhat=0` root-dependent amplitudes recover the existing `U=0` constants.
4. Equations (2)-(5) satisfy the dominant mass-action and field balances.
5. Full WLC roots below the threshold have positive compressibility branch
   labels and physical monomer chemical potentials trending toward equation
   (5).
6. No global-stability claim is made from pressure equality alone; local
   instability is sufficient to exclude the upper root.

## Claim boundary

This closes local mechanical stability and leading tail corrections.  It does
not compute a nucleation barrier, interfacial tension, or a different phase
that may replace the branch beyond the saddle node.
