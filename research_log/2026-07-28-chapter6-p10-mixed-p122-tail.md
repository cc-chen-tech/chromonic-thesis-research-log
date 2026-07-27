# Chapter 6 count-resolved P10/P122+ mixed tail closure

## The remaining obstruction

The finite P10-count C3/C4 cover closes every `P0--P120` angular block over
the physical `P2468` base cover. It does not by itself enclose paths that
contain at least one P10 slot and visit the omitted `P122+` shell.

Reusing the P12+ multiplier certificate is invalid: the normalized P10
Gaunt direction is not contained in the entrywise P12+ hull. On the
authoritative `P0--P60` basis, 181 matrix entries fail that containment
test. The mixed tail therefore needs its own fixed-mass multiplier path.

## Two count variables

Let `t` mark P10 insertions and `u` mark a signed sum of P12+ insertions.
For total order at most four, the marked-tail aggregate and mass series are

```text
A(t,u) = sum A_(r,s) t^r u^s,
M(t,u) = sum M_(r,s) t^r u^s.
```

The projected fixed-mass multiplier is first enclosed on the interval hull
of all normalized `P10,P12,...,P120` directions. If its one-parameter
coefficient bounds are `m_j`, the bivariate generator uses

```text
|lambda(t,u)| <= sum_(j=1)^4 m_j (|t|+|u|)^j.
```

Thus the scalar multiplier contribution at `(r,s)` is bounded by
`binomial(r+s,r) m_(r+s)`.

The P10 exterior block norms are retained explicitly. A signed sum of `s`
P12+ directions uses the dimension-free multiplication bound
`||sum P_l|| <= s`. The marked comparison matrix records exactly those paths
that visit `P122+` and return to the retained endpoint.

## Fixed-mass Schur correction

The marked exterior has a small constant mass residual. It is first removed
by the monotone bracket

```text
M(0)-M(d) >= chi*d - L3*d^2/2.
```

After that base shift, write the remaining multiplier displacement as
`delta(t,u)`. Coefficient by coefficient,

```text
delta_(r,s) <= 1/chi_* [
  E + delta*(L2-chi_*)
    + delta^2*L3/2!
    + delta^3*L4/3!
    + delta^4*L5/4!
]_(r,s).
```

The stationary Legendre transform cancels the linear multiplier term. The
remaining correction through total order four is

```text
R = delta^2*L2/2 + delta^3*L3/3 + delta^4*L4/8.
```

For a block with `r` P10 slots and `s=k-r` P12+ slots, the complete exterior
addition to the normalized finite block is

```text
C_ext_(k,r) = r! * (A_(r,s) + R_(r,s)) / rho_-.
```

The complete block `C_finite_(k,r)+C_ext_(k,r)` is then inserted into the
orthogonal P10-count budget from the finite cover.

## Arb wrapping defect and repair

The first bivariate prototype represented the complete triangular polynomial
algebra by one large Arb block matrix. With fourth-order multiplier
coefficients near `1.2e4`, generic matrix-exponential wrapping polluted the
constant mass interval: the nominal `(0,0)` coefficient changed when only
the `u` direction bound changed. This is mathematically impossible.

The repaired evaluator computes five rigorous univariate slices

```text
u = z*t,  z in {-2,-1,0,1,2},
```

and reconstructs each total-degree polynomial with an Arb-enclosed
Vandermonde inverse. Lower-order recursions no longer see higher-order block
magnitudes. The constant coefficient is direction independent, and the
mixed scalar coefficient tests and marked-tail diagonal comparison both
pass.

## Authoritative cover

The finite source and mixed-tail transport both contain 478 unique P2468
leaves with no failed record:

```text
maximum complete C3 combined upper =  516.508199617991
maximum complete C3 leaf           = 4.0.0.0
maximum complete C4 combined upper = 2603.24614022617
maximum complete C4 leaf           = 2.0.3.0
mixed fourth-tensor target         = 2701.73608171408
C4 absolute margin                 =   98.4899414879105
C4 margin factor                   =    1.03783351100229
```

The C3 and C4 extrema occur on different leaves. A single representative
cell would therefore not certify the cover.

The committed mixed-tail artifact is

```text
data/processed/chapter6-p10-split-c34-mixed-tail/
  chapter6_p10_split_c34_mixed_tail_cover_v1.jsonl.gz
```

with gzip SHA256
`fdd710692729acee839551d0ee1dbb92321996284fc2f392771c916a57f42370`.

## Claim boundary

Established:

- finite `P0--P120` P10-count C3/C4 over all 478 P2468 leaves;
- infinite-chain-length `P122+` mixed paths separated by P10 slot count;
- fixed-mass base shift and bivariate Schur correction;
- complete P10-containing C3/C4 budgets below the target.

Not established:

```text
nonzero P10 base coordinate       = 0
full P2468 local theorem          = 0
continuum source enclosed         = 0
continuum coercivity              = 0
full-sphere arbitrary orientation = 0
```

This closes the axisymmetric, zero-P10-base, P10-containing C3/C4 sector. It
does not turn that sector certificate into the full Chapter 6
arbitrary-orientation theory.
