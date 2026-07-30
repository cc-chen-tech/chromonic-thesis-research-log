# Chapter 6 WLC outward length-tail ledger

## Question

After the `L=200` source-specific Sobolev tail creates a positive contraction
ball, can the complete aggregate-length tail be removed from the still-open
outward nonlinear response without imposing a maximum chain length?

The answer is yes for the analytic `n>200` ledger.  This is not yet a proof of
the finite `n<=200` response or of the full Chapter 6 theorem.

## Proof point

The authoritative checker uses

```text
angular cutoff L             = 200
length split N               = 200
working field radius r_h     = 0.025
full interaction embedding E = 2.0292267479275656
working energy radius r_E    = 0.012319963762320953
```

The fixed-mass multiplier can move by at most the field perturbation.  Hence
the transfer generator is controlled on the shifted gap

```text
sigma = tau - 2 r_h = 0.1747148367922813
q     = exp(-sigma) = 0.8396964371607426.
```

## Exact infinite length moments

For each `k<=4`, the code evaluates

```text
S_k(a) = sum_(n=a)^infinity n^k q^n
```

by expanding `n=a+m` and using the rational generating functions for
`sum m^j q^m`.  There is no numerical upper length cutoff in this step.

Global moments use `a=1`; tail moments use `a=201`.  The multiplier derivative
bounds must use the global moments because the fixed-mass constraint couples
all lengths:

```text
Lambda_2 = 4 z E^2 S_3(1) / M
         = 28613.2645560

Lambda_3 = [8 z E^3 S_4(1) + 6 z E S_3(1) Lambda_2] / M
         = 607853865.453.
```

A previous exploratory calculation risked confusing

```text
activity prefactor z          = 0.7408182206817179
semigroup decay prefactor C   = 4.94519603617898.
```

They are different quantities.  The authoritative checker rejects a row that
substitutes `C` for `z`.

## Fourth derivative and polarization

The diagonal tail inequality is

```text
D4_diag_tail = [8 z E^4 S_4(201)
                + 6 z E^2 S_3(201) Lambda_2
                + z E S_2(201) Lambda_3] / M
             = 0.0556247603080.
```

The diagonal homogeneous-polynomial bound is converted to a conservative real
symmetric four-linear norm with

```text
P4 = 4^4/4! = 10.6666666667.
```

The variation of the third derivative tensor across the energy ball is then

```text
Delta_C_tail <= P4 D4_diag_tail r_E
              = 0.00730981366701.
```

It is essential to include both `P4` and `r_E`: the former changes a diagonal
fourth derivative into a multilinear norm, while the latter changes a fourth
derivative bound into variation of the third derivative tensor.

## Live budget

The `r_h=0.025` source ball and the finite center tensor diagnostic give

```text
low-response variation budget          = 0.354086499271
finite center tensor linear charge      = 0.004896532304
outward response remainder              = 0.349189966968
outward tensor-variation allowance      = 28.3434248432
analytic n>200 tail charge               = 0.00730981366701
remaining finite tensor allowance       = 28.3361150295.
```

The full checker recomputed the `L=80,120,160,200` source sequence and the
30-direction fixed-mass center tensor, then passed every algebraic identity.

## Claim boundary

Closed here:

- exact-form infinite geometric moment sums through order four;
- global fixed-mass multiplier derivative bounds used in the tail;
- polarization and energy-radius conversion;
- a positive finite-response allowance after charging all `n>200` lengths.

Still open:

- interval arithmetic for finite lengths `n<=200`;
- interval control of the retained angular block and its high-angular tail;
- a certified outward low tensor on the whole ball;
- continuum source enclosure, coercivity, and the terminal Chapter 6 theorem.

Accordingly, all interval and theorem promotion flags remain false.  The
current floating-point checker is an auditable analytic ledger, not an Arb
certificate.

## Next step

Use block-triangular matrix exponentials to represent Frechet derivatives for
each finite `n<=200`, evaluate the retained angular block with Arb ball
arithmetic, and derive a separate analytic high-angular tail.  The resulting
interval sum must fit inside `28.3361150295`; only then can the finite low tensor
flag be considered for promotion.
