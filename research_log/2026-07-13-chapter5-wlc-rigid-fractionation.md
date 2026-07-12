# Chapter 5 Rigid-Limit WLC Fractionation

## Result

The singular high-persistence binodal implies a stronger fractionation law
than a simple increase of mean nematic length:

```text
<l>_N/<l>_I ~ l_p^(1/2),
l_crossover ~ log l_p,
l_crossover/<l>_N -> 0.
```

Thus the population scale of the N phase diverges parametrically faster than
the length separating N-depleted and N-enriched aggregates.

## Mean-length ratio

The high-persistence boundary layer gives

```text
<l>_I -> m_I*,
<l>_N ~ M l_p^(1/2).
```

Therefore

```text
<l>_N/<l>_I
 ~ (M/m_I*)l_p^(1/2).                              (1)
```

For `beta=1`, `J=0`, and `d=1`,

```text
m_I*=1.48225556465,
M=0.790431598114,
M/m_I*=0.533262695695.
```

## Relative-tail exponent

The limiting isotropic distribution is

```text
rho_l^I=q(r_I*)^l,
q=exp(-beta J),
```

while the dominant nematic tail is

```text
rho_l^N
 ~q(2/alpha_N)exp(-delta_N l),
delta_N=M^(-1)l_p^(-1/2),
alpha_N=A l_p^(4/5).
```

With `Lambda_I=-log r_I*`, the exact relative-tail identity becomes

```text
t_N-t_I
 =Lambda_I-M^(-1)l_p^(-1/2)+o(l_p^(-1/2)).        (2)
```

For the reference parameters,

```text
Lambda_I=1.12284604612.
```

The nematic absolute tail gap closes, but its tail still becomes increasingly
long relative to the isotropic tail.  Absolute normalizability and relative
enrichment are therefore different statements:

```text
t_N<0       ensures the N phase is normalizable,
t_N-t_I>0   ensures long chains prefer N relative to I.
```

## Logarithmic crossover

The tail ratio is

```text
rho_l^N/rho_l^I
 ~(2/alpha_N)exp[(t_N-t_I)l].                      (3)
```

Setting this ratio to one gives

```text
l_x=log(alpha_N/2)/(t_N-t_I).                     (4)
```

Using the leading limits,

```text
l_x
 ~[4/(5Lambda_I)]log l_p+O(1),                    (5)
```

with coefficient

```text
4/(5Lambda_I)=0.712475234485.
```

Equations (1) and (5) imply

```text
l_x/<l>_N
 =O(log l_p/l_p^(1/2))->0.                        (6)
```

This is the high-rigidity fractionation mechanism: an asymptotically
vanishing fraction of the characteristic N-chain scale remains on the
short-chain side of the crossover.

## Binding energy

The common stacking factor `q` cancels directly in equation (3).  Binding
energy enters indirectly through `r_I*`, the limiting osmotic pressure, and
the amplitudes `M` and `A`.  Hence `J` changes all prefactors and the
logarithmic coefficient, but does not create an additional direct phase bias.

## Regenerated finite-persistence endpoints

Reproduction command:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_rigid_fractionation.py
```

The script regenerates degree-28 coexistence roots through length continuation
`20 -> 40 -> 80 -> 160`.  Direct `Lmax=160` cold start is not reliable.

| `l_p` | exact mean ratio | first N-enriched length | exact relative tail | asymptotic mean ratio | asymptotic crossover | asymptotic relative tail |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.429527 | 4 | 0.327918 | 1.686325 | 2.029653 | 0.722776 |
| 30 | 2.039009 | 4 | 0.534796 | 2.920800 | 2.630300 | 0.891866 |
| 100 | 3.564617 | 5 | 0.707994 | 5.332627 | 3.321232 | 0.996333 |

The finite endpoints are not yet at their leading prefactors, but all three
predicted trends are present:

- the mean-length ratio grows rapidly;
- the crossover moves only from length 4 to 5;
- the relative tail exponent increases toward `Lambda_I`.

The exact crossover divided by the nematic mean length decreases as

```text
1.4057, 1.0639, 0.8010.
```

Both absolute tail exponents are negative at every endpoint, and the terminal
length-ratio slopes agree with the exact spectral difference to below
`7e-14`.

## Claim boundary

Established:

- the square-root divergence of the mean-length ratio;
- the finite limiting relative-tail exponent;
- the logarithmic crossover law and its coefficient;
- regenerated finite-persistence trend agreement with normalizable tails.

Not established:

- uniform subleading corrections to the crossover;
- a persistence-independent error bound for the harmonic overlap;
- infinite-modal convergence as `l_p` tends to infinity.

The last item remains essential because the angular modal demand itself grows
as `l_p^(2/5)`.
