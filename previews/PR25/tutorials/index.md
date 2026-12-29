# Tutorials

These pages are for anyone who builds models in Julia, and needs a number in one to depend on age, place or other groups. They assume you can load a table, and nothing about formulas.

## A first example

The risk of death rises with age. `effects` turns that sentence, written as a formula, into a function that gives a risk for each row of a table. The example uses these packages:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableFormulas.jl")
Pkg.add(["StatsModels"])
```

```julia
using ComposableFormulas: effects, logit
using StatsModels

ages = [(; age) for age in (:child, :adult, :old)]
p = effects(@formula(logit(p) ~ 1 + age), ages)
```

```ansi
effects(@formula(logit(p) ~ 1 + age), 3 rows)
```

`coefnames` says what each parameter is.

```julia
coefnames(p)
```

```ansi
(fixed = ["(Intercept)", "age: adult", "age: old"],)
```

The first is the risk for a child, on the logit scale, and the others compare each age with a child. `fixed` has a number for each.

```julia
risk = p((; fixed = [logit(0.01), 1.5, 3.5]))
round.(risk; digits = 3)
```

```ansi
3-element Vector{Float64}:
 0.01
 0.043
 0.251
```

These are the risks for a child, an adult and an older person. The effects add up on the logit scale, so they stay between 0 and 1.

## Where to go next
- [Effects of groups](/tutorials/groups#groups) covers each kind of term, with a plot for each.

- [Fitting a formula](/tutorials/fitting#fitting) estimates the effects from data.

- [From a formula to infections](/tutorials/renewal#renewal) fits a renewal model for two places.

- [Formulas in a patient pathway](/tutorials/pathway#pathway) fits formulas for the delay and the risk of death of each patient.

- [Settings that differ between groups](/tutorials/separate#separate) gives each place a `σ` of its own, or lets places inform each other.

- [If you know brms or lme4](/how-to/brms#brms) puts their formulas beside the ones here.

- Full interface: [Public API](/lib/public#public-api).

- Problems and questions: open an issue on the [GitHub repository](https://github.com/EpiAware/ComposableFormulas.jl).
