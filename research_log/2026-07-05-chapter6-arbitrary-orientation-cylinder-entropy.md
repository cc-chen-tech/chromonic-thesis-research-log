# Chapter 6 Arbitrary-Orientation Cylinder Entropy

## Question

Chapter 6 derives rigid-cylinder mixing entropy for aligned cylinders. The
missing case is a nematic or partially ordered phase where cylinders have an
orientation distribution instead of all being parallel.

The useful first closure is to replace the aligned scalar excluded volume by an
ODF-averaged excluded volume:

```text
Vbar_ex[f] = integral integral f(Omega) f(Omega')
             V_excl(Omega, Omega') dOmega dOmega'
```

For slender cylinders, the leading Onsager pair excluded volume is:

```text
V_excl(Omega, Omega') = 2 L^2 D |sin gamma|.
```

## Free-Energy Closure

For one rigid-cylinder species with number density `rho` and ODF `f`, the first
arbitrary-orientation Chapter 6 closure is:

```text
f_total / kT
  = rho (log rho - 1)
  + rho integral f(Omega) log f(Omega) dOmega
  + 1/2 rho^2 Vbar_ex[f].
```

This separates:

```text
ideal aggregate mixing
orientational entropy
second-virial excluded-volume entropy
```

The implemented axisymmetric half-range form reuses the Chapter 5 Onsager
kernel:

```text
Vbar_ex[f] = 2 L^2 D integral f(mu) K[f](mu) dmu.
```

## Boundary Checks

Two limits anchor the formula:

```text
isotropic ODF: <|sin gamma|> = pi / 4
parallel aligned rods: leading 2 L^2 D |sin gamma| term tends to 0
```

The aligned result is only the leading slender-rod angular term. A finite
cylinder has end-cap and diameter-order contributions that are outside this
first closure.

## Meaning

This is the first answer to the Chapter 6 arbitrary-orientation question. It
does not yet produce the full less-dilute entropy of Chapter 6 for arbitrary
orientation. The next stronger model should insert the same `Vbar_ex[f]` into a
Parsons-Lee or scaled-particle finite-density expression so that the aligned
Chapter 6 entropy appears as a controlled limit rather than a separate formula.
