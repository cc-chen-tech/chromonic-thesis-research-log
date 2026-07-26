# Chapter 6 WLC: centered Schur-Neumann transport for C2

## Target

For the fixed P16/P18 high directions and a P2468 base point `x`, write

```text
H(x) = G0 + V[x] - lambda(x) I,
B(x) = exp(H(x)),
R(x) = (I - B(x))^(-1).
```

For `a,b` in `{h,k,lambda}`, define the marked two-insertion aggregate

```text
A_ab(x) = (z/rho) <e0, D2 R(x)[E_a,E_b] e0>.
```

The exact fixed-mass identity is

```text
F_hk(x) = X(x) - Y(x) S(x)^(-1) Z(x),

X = A_hk,
Y = A_(h lambda),
Z = A_(k lambda),
S = A_(lambda lambda).
```

The required tensor is the second low-mode jet of `F_hk`.  Transport must
therefore retain the complete second jets of `X,Y,Z,S`, not just the final
source-center C2 number.

## Why existing C3/C4 do not transport C2

The existing normalized constants classify arguments inside the fourth
derivative tensor:

```text
C2: D_h D_k D_u D_v F,
C3: D_h D_k D_l D_u F,
C4: D_h D_k D_l D_m F.
```

Differentiating `C2(x)` with respect to the P2468 base point instead produces

```text
D_x D_h D_k D_u D_v F,
```

a fifth derivative with two high and three low arguments.  It is neither the
existing C3 nor C4 sector.  The high-sector orthogonality and normalization
used for those constants also do not apply to a P2468 base displacement.

## Marked-jet Neumann identity

Use the exponential symmetric second-jet norm

```text
||J||_tau = ||J0|| + tau ||J1|| + (tau^2/2) ||J2||.
```

It is submultiplicative for the jet convolution.  For each marked lift,

```text
R_x - R_0 = R_0 DeltaB R_x.
```

If

```text
eta = ||R_0||_tau ||DeltaB||_tau < 1,
```

then

```text
||Delta A_ab||_tau
 <= (z/rho)
    ||R_0||_tau^2 ||DeltaB||_tau / (1-eta)
 =: d_ab.
```

The code now implements this scalar geometric gate in
`chapter6_neumann_jet_increment_bound`.

## Schur transport inequality

Let

```text
a = ||S0^(-1)||_tau,
theta = a d_S < 1,
b = a / (1-theta).
```

Submultiplicativity and the inverse resolvent identity give

```text
E_tau <=
    d_X
  + d_Y (||Z0||_tau + d_Z) b
  + ||Y0||_tau d_Z b
  + ||Y0||_tau ||Z0||_tau a d_S b.
```

In four low dimensions,

```text
||D2 DeltaF_hk||_F <= 8 E_tau / tau^2.
```

The final sufficient condition is

```text
[
  T_F(0) + 8 E_tau / tau^2
] / (h16 h18)
< 4440.11965684677.
```

The checked source constants are

```text
T_F(0)          = 7.51306867858586e-5
h16 h18         = 0.0253662405625903
raw target      = 112.629143342261
z/rho           = 0.269782392350467
S0              = 21.136612543603 / 2.745984325468291
                = 7.69728084299914.
```

Equivalently, the Schur increment must satisfy approximately

```text
E_tau < 14.0786 tau^2.
```

The conditional inequality is implemented in
`evaluate_chapter6_c2_schur_transport`.  It rejects `eta >= 1` and
`a d_S >= 1`, and it cannot promote all-degree or continuum claims.

## Analytic-radius audit

Existing certified inputs include

```text
physical energy radius r       = 0.012319963762321
source aggregate gap           = 0.224714836792115
full generator embedding       = 2.02922674792757
||D lambda(0)||_F              = 1.43737779582
uniform L2                     = 0.888780307183542
uniform L3                     = 15.3721214907968.
```

A conservative uncentered generator displacement is

```text
delta_H <= r (E_full + ||D lambda(0)||)
           + (L2/2) r^2
         = 0.0427758925645221.
```

With

```text
||R0|| <= 1 / [1-exp(-0.224714836792115)]
       = 4.96879494111357
```

and the conservative self-adjoint exponential estimate

```text
||DeltaB|| <= exp(delta_H)-1,
```

the ordinary-matrix Neumann ratio is at most about `0.2172`, below one.

The authoritative Arb checker now encloses the centered embedding by two
independent bounds:

```text
Frobenius-Gram embedding upper        = 7.60201734563108
individual operator RSS upper        = 2.37636557530566
E_c                                  = 2.37636557530566.
```

The second line follows from

```text
||sum_i u_i M_i||_op
 <= sum_i |u_i| ||M_i||_op
 <= [sum_i ||M_i||_op^2]^(1/2)
```

with every eigenvalue of each symmetric centered direction matrix enclosed by
Arb.  Taking the smaller of two independently valid upper bounds preserves
rigor.  The resulting checked values are

```text
delta_H(centered) upper              = 0.0293441879810475
ordinary resolvent Neumann ratio     = 0.147965600608020 < 1.
```

The certificate is reproduced by

```text
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_c2_centered_embedding.py --mode full
```

These numbers certify neither the marked-jet transport nor the final C2
budget.  They establish that the basic resolvent analytic domain is not the
obstruction.  The remaining quantitative issue is preserving the Schur
correlation inside the marked second-jet norm.

## Source Schur-jet certificate

The same exact P2468 quadratic frame was used to reconstruct the source
second jets of the complete Schur quartet.  For

```text
tau = 0.012319963762321,
```

the authoritative Arb result is

```text
||X0||_tau                    <= 0.000262926863068289
||Y0||_tau                    <= 0.000940101188233592
||Z0||_tau                    <= 0.000187185426335929
||S0^(-1)||_tau               <= 0.130373011625032
||D2 F_hk(0)||_F              <= 7.51306868157898e-5.
```

The last line agrees with the independently reconstructed source-center fixed
mass tensor.  The certificate uses all ten anchored quadratic directions,
intersects their common constant terms, extracts the gradient from the four
pure coordinate paths, and reconstructs the Hessian by the exact rational
frame inverse.  It is reproduced by

```text
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_c2_source_schur_jets.py --mode full
```

This closes the source-norm item.  The remaining quantitative certificate is
the marked lifted-transfer increment over the already certified P2468 ball.
Once its four Schur-block increments are enclosed, the scalar Schur-Neumann
gate above can be evaluated without further source computation.

The depth-5 low-mode cover remains an input because it supplies the uniform
`L2,L3` multiplier bounds and physical gap.  This route removes the need to
recompute P16/P18 C2 on every one of its 478 leaves; it does not remove the
logical dependence on the low-mode cover.

## Claim boundary

Even if this transport closes, it establishes only:

```text
finite L60 angular space               = 1
P16/P18 pair                           = 1
complete physical P2468 base ball      = 1
infinite aggregate-length resolvent    = 1
uniform normalized P16/P18 C2          = 1
```

It does not by itself establish:

```text
all high-degree pairs                  = 0
uniform C3/C4                          = 0
full P16+ multihigh sector             = 0
continuum angular source               = 0
continuum coercivity                    = 0
```
