# Chapter 5 Converged One-Species ODF Iteration

## Question

The previous step implemented one damped Onsager natural-iteration update. The
next numerical requirement is to iterate that update to convergence and record
diagnostics:

```text
free-energy history
fixed-point residual history
nematic order-parameter history
```

This is still a one-species ODF baseline. It does not yet include the
length-dependent `f_l(theta)`, the self-assembly constraint for `lambda_1`, or
the fully coupled thesis `H(theta)` equation.

## Solver

Starting from an initial normalized ODF, the solver repeatedly applies:

```text
K[f](mu) = integral <|sin gamma|>_phi f(mu') dmu'
f_candidate(mu) proportional to exp[-2 c K[f](mu)]
f_next = normalize((1 - damping) f + damping f_candidate)
```

The residual is:

```text
max_mu |f_next(mu) - f(mu)|
```

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
converged_natural_iteration
converged  iterations  final_residual       initial_free_energy  final_free_energy  final_S
True       338         9.819595248040e-09   3.301516421760      3.141591046423     -0.000001386689
```

The tested aligned seed relaxes to the near-isotropic fixed point under this
one-species dimensionless baseline. That is useful as a stability and
bookkeeping check: the code now records the path to a fixed point rather than
only one update.

## Interpretation

This closes the first small part of the Chapter 5.4.5 numerical route:

```text
ODF grid -> Onsager kernel -> natural iteration -> convergence diagnostics
```

The next step is to lift this from one ODF to length-dependent ODFs:

```text
f_l(mu) proportional to exp[-2 d rho l H(mu)]
```

and then couple the ODF update to the Chapter 3 aggregate-length distribution
through `lambda_1`.
