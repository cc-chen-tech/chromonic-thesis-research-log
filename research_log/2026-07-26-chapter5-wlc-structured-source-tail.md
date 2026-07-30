# Chapter 5 WLC: structured stationary-source angular tail

## Result

The stationary nematic field above `P60` has been enclosed for the Chapter 5
baseline source

```text
l_p                    = 10
rho_N                  = 2.365513476625477
angular excluded scale = 1
```

without substituting the distinct Chapter 6 ordered density.  The production
checker uses the shell split

```text
low       : P0--P60
buffer    : P62--P120
tail      : P122 and higher
explicit stationary tail through P240
finite Gaunt audit through P360.
```

The exact selection-rule requirement is

```text
explicit terminal degree >= 2 * buffer maximum degree.
```

It ensures that the analytic `P242+` remainder cannot act inside the
low--low, low--buffer, or buffer--buffer blocks.  Only blocks touching the
infinite tail receive that remainder.

## Source-specific enclosure

The authoritative run under `PYTHONWARNINGS=error` gives

```text
P242+ scalar remainder upper = 0.0195923679537814
complete P62+ scalar upper   = 0.0769369630656157
```

and the symmetric shell operator-norm majorant

\[
\begin{pmatrix}
0.00887614512662041 & 0.0156437285318443 & 0.0280852121552520\\
0.0156437285318443  & 0.0142130940833569 & 0.0373655225142842\\
0.0280852121552520  & 0.0373655225142842 & 0.0769369630656157
\end{pmatrix}.
\]

Every finite rectangular block norm, the Gaunt support audit, and the
analytic remainder gate closed.  This matrix is appreciably sharper than
charging the complete scalar `P62+` tail to every shell block.

## Implementation boundary

The underlying shell theorem no longer hardcodes the original Chapter 6
`P60/P120` values.  It accepts any valid even split satisfying

```text
source maximum < buffer maximum,
explicit terminal >= 2 * buffer maximum.
```

The Chapter 5 production checker deliberately selects the already audited
`P60/P120/P240` split because all common `(P2,P4,P6,P8)` directions and the
first high direction `P12` lie in its low shell.

Closed:

- the source-specific `P62+` stationary-field coefficient envelope;
- the finite Gaunt shell audit;
- the structured low/buffer/tail coupling matrix;
- the analytic `P242+` remainder allocation.

Still open:

```text
finite P2468 source ball              = false
uniform P12+ response comparison      = false
preconditioned stationary source      = false
continuum angular root error          = false
continuum coercivity                   = false
```

The shell matrix is one input to the marked semigroup comparison.  It is not
by itself an enclosure of the nonlinear stationary source or of the
continuum binodal.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/check_chapter5_wlc_structured_source_tail.py --mode full

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src \
  .venv/bin/python -m pytest -q \
  tests/test_check_chapter5_wlc_structured_source_tail.py \
  tests/test_chapter6_wlc_projection_exterior.py
```
