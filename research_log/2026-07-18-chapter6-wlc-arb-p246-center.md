# Chapter 6 Arb P246 source-center tensor

## Question

Does the fixed-molecular-mass WLC source have a complete, rigorously enclosed
fourth response on the interaction-whitened `P2/P4/P6` subspace, including all
mixed derivatives and all aggregate lengths?

## Construction

The calculation uses the authoritative L60 source, three live Gaunt matrices,
and the live `P2/P4/P6` interaction weights.  For each of 15 integer vectors
`v`, Arb constructs the normalized direction

```text
u = v / sqrt(v dot v)
```

without a binary64 normalization step.  The existing fixed-mass interval
Newton calculation then encloses the multiplier jet through order four, the
finite `N<=200` recurrence, and the analytic tail for every `n>200`.

The normalized directional fourth derivatives are converted back to
homogeneous values by `||v||^4`.  A stored exact rational inverse of the
15 by 15 matrix

```text
A[v,alpha] = multinomial(4; alpha) v^alpha
```

reconstructs all symmetric tensor entries.  The inverse identity is tested
over exact rational arithmetic; its largest denominator is 24.

## Authoritative result

The command

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python \
  scripts/check_chapter6_wlc_arb_p246_center.py --mode full
```

closed at 128-bit precision in 164.13 seconds.  Independent components are
listed in `(P2,P4,P6)` multi-index order:

```text
T_004 = [-0.00283710613376, -0.00283710568813]
T_013 = [-0.00382108943886, -0.00382108315403]
T_022 = [-0.00482088185414, -0.00482087938155]
T_031 = [-0.00411567508101, -0.00411566623447]
T_040 = [ 0.00594663789507,  0.00594664140065]
T_103 = [-0.00512408876954, -0.00512397552944]
T_112 = [-0.00652815793970, -0.00652799785551]
T_121 = [-0.00417434346967, -0.00417420635843]
T_130 = [ 0.0184449559042,   0.0184451320743 ]
T_202 = [-0.00925734983615, -0.00925726667961]
T_211 = [-0.00231638593934, -0.00231627928537]
T_220 = [ 0.0519572548656,   0.0519573521402 ]
T_301 = [ 0.0207742852915,   0.0207744562068 ]
T_310 = [ 0.165286664110,    0.165286923478  ]
T_400 = [ 0.685759900219,    0.685760092177  ]
```

The direct symmetric-tensor norm and budget are

```text
Frobenius upper bound       = 0.774947545143
working energy radius      = 0.012319963762320953
center variation charge    = 0.00954732567386
finite outward allowance   = 28.3361150295
remaining allowance        = 28.3265677038
```

The P2 diagonal remains dominant, but the nonzero `P2^3 P4` and `P2^2 P4^2`
entries show that a one-mode diagonal estimate is not the complete low-mode
response.  Direct tensor reconstruction also avoids the global real
polarization factor used by the earlier P2-only diagnostic.

## Claim boundary

Established:

```text
15 fixed-mass all-length directional jets enclosed
exact P246 fourth-tensor frame certified
p246_center_tensor_enclosed=1
p246_center_budget_positive=1
```

Not established:

```text
p246_ball_tensor_tube_enclosed=0
source_specific_p246_ball_certified=0
finite_angular_interval_certified=0
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

This is a theorem at the source center, not a uniform theorem on the physical
three-dimensional energy ball.  The next proof obligation is a parameterized
interval-Newton box cell that encloses one multiplier graph and all 15
directional jets for every base point in the box.  Only a complete adaptive
cover can promote the P246 ball flag.  Modes `P8` through `L60` and the
continuum angular tail remain separate obligations after that.
