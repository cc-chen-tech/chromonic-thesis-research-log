# Chapter 6 WLC-Solvent Mean-Field Crossover Design

## Objective

Determine how the unified Maier-Saupe term changes the explicit-solvent WLC
high-persistence boundary layer, and explain the observed loss of the ordered
branch without fitting a branch offset.

## Distinguished scaling

Along the `U=0` boundary layer,

```text
rho_N~R l_p^(1/5).
```

The Maier-Saupe pressure is

```text
Pi_MS=-U L_0^2 rho_N^2/2.
```

It competes with the `O(1)` Onsager pressure only under the distinguished
joint limit

```text
U=Uhat l_p^(-2/5).                                 (1)
```

Fixed `U>0` corresponds to `Uhat=U l_p^(2/5) -> infinity` and therefore cannot
remain on the `U=0` rigid boundary layer indefinitely.

## Pressure-amplitude equation

Let

```text
C=d^(2/3)pi^(1/3)/sqrt(2),
d=D L_0^2.
```

The leading pressure balance is

```text
Pi_I*=C R^(5/3)-(Uhat L_0^2/2)R^2.                 (2)
```

The Maier-Saupe field curvature is only
`O(l_p^-1/5)` under equation (1), while the Onsager curvature is
`O(l_p^(3/5))`; it does not change the leading angular localization.

## Saddle-node threshold

For `Uhat>0`, the right side of equation (2) has a maximum at

```text
R_turn=[5C/(3 Uhat L_0^2)]^3.                     (3)
```

The two pressure roots coalesce when this maximum equals `Pi_I*`.  The exact
critical scaled attraction is

```text
Uhat_c=(5C/(3L_0^2))[C/(6Pi_I*)]^(1/5).           (4)
```

For `0<Uhat<Uhat_c`, equation (2) has a lower root continuously connected to
the Onsager solution and a higher root beyond the pressure maximum.  At the
critical value they merge; above it no high-persistence pressure root exists.

For fixed physical `U>0`, the leading persistence ceiling is

```text
l_p,c=(Uhat_c/U)^(5/2).                            (5)
```

This is a branch-existence scale, not a prediction that all finite-cutoff
solvers fail at exactly that value.

## Verification gates

1. `Uhat=0` recovers the WLC-solvent Onsager density amplitude.
2. Subcritical strengths produce two positive pressure roots with the turning
   point between them.
3. The critical analytic amplitude is a double root.
4. Supercritical strengths produce no roots.
5. The fixed-`U` ceiling satisfies `U l_p,c^(2/5)=Uhat_c`.
6. Existing WLC-solvent and rigid-asymptotic tests remain green.

## Claim boundary

The result is a leading homogeneous-uniaxial saddle-node theory.  It does not
select global stability between the two amplitude roots, compute subleading
chemical-potential shifts, or cover a fixed-`U` branch after it leaves this
boundary layer.
