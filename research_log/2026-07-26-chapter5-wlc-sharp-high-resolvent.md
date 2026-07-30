# Chapter 5 sharp continuum gap and P18+ high channels

## Result

The baseline exact-in-length `L=400` source now has a rigorous sharp
continuum angular-gap enclosure, and the resulting nested high resolvent
certifies the principal and projector fourth-order channels for every even
high insertion of degree at least 18.

This is a strict constructive improvement after the dimension-free Cauchy
no-go.  It does not yet certify the transverse fixed-mass response or the
finite intermediate modes `P10,P12,P14,P16`.

## Sharp source gap

The source isolation based on a linear cross-block charge gives

```text
old conditional source gap lower = 0.546353645801232.
```

The refined calculation encloses the two largest eigenvalues of the complete
finite `L=400` generator with 128-bit Arb arithmetic:

```text
principal eigenvalue lower =  0.946709151252428
second eigenvalue upper    = -0.211657566620931.
```

The known `L400` field is extended exactly.  Above the split,

```text
tail block spectral upper = -8098.62454933491
finite-tail cross norm    =     0.639528089150359.
```

The min--max bound charges this cross block quadratically rather than
subtracting its norm linearly.  The second continuum eigenvalue is therefore
at most `-0.211607063370138`, and

```text
known-source gap lower       = 1.15831621462257
unknown potential tail       = 0.0117839004244873
exact continuum gap lower    = 1.13474841377359
physical-ball gap lower      = 1.12674841324255.
```

## Nested P10+ resolvent

The nested construction retains the complete known source field while
splitting corrections after `P8`.  With the sharp gap consumed and the
physical operator radius `0.00400000026552`, it gives

```text
P10+ high block spectral upper = -4.44281188660414
Riesz high-block margin        =  4.81036293054528
full resolvent upper           =  1.77501914047025
high-row resolvent upper       =  0.450784018600611
high projector row upper       =  0.253960088836669.
```

The high-row value is smaller than the `0.67498036` obtained with the old
linear-loss gap.  The larger sharp contour makes the projector row itself
slightly larger, but the complete multilinear bounds improve because they
contain several full-resolvent factors.

## Harmonic localization

The common retained block ends at degree 8.  An insertion supported on even
degrees at least 18 satisfies

```text
18 > 2 * 8,
```

so the exact Legendre triangle rule gives `P_8 V_high P_8=0`.  The complete
interaction-energy embedding of all degrees `P18+`, including the analytic
tail above 400, is

```text
E_P18+ = 0.520265310768869.
```

With the full interaction embedding `1.927625579144212`, the localized
principal bounds are

```text
first derivative  =   0.289144515984451
second derivative =   1.32659918490627
third derivative  =  27.8918930436820
fourth derivative = 572.604771569523
```

and the fourth projector derivative is bounded by

```text
508.192214730248.
```

Both fourth-order channels lie far below the complete retained-low
fourth-response budget `42744.492477...`.

## Claim boundary

Closed:

```text
sharp continuum generator gap conditional on the L400 source = true
nested P10+ high resolvent                                   = true
P18+ principal channel                                      = true
P18+ projector channel                                      = true
```

Open:

```text
finite P10,P12,P14,P16 middle modes = false
P18+ transverse fixed-mass channel  = false
complete high tensor                = false
continuum stationary source         = false
continuum coercivity                 = false
```

The word `conditional` refers to the fact that the finite `L=400` source is
the center of the continuum-generator enclosure; the nonlinear continuum
stationary root has not yet been validated.  The generator result is still
rigorous as a conditional operator certificate and is not promoted to a
free-energy theorem by itself.

## Reproduction

Quick deterministic ledger replay:

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_sharp_high_resolvent.py --mode smoke
```

Authoritative source, Arb spectrum, and nested resolvent reconstruction:

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_sharp_high_resolvent.py --mode full
```

The full replay constructs Gaunt blocks through degree 808 and is expected to
take several minutes on the tested macOS Accelerate runtime.
