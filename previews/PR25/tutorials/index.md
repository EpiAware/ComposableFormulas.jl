# Tutorials

These pages are for anyone who builds models in Julia, and needs a number in one to depend on age, place or other groups. They assume you can load a table, and nothing about formulas.

## A first example

The risk of death rises with age. `predictor` turns that sentence, written as a formula, into a function that gives a risk for each row of a table. The example uses these packages:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableFormulas.jl")
Pkg.add(["StatsModels"])
```

```julia
using ComposableFormulas: predictor, logit
using StatsModels

ages = [(; age) for age in (:child, :adult, :old)]
p = predictor(@formula(logit(p) ~ 1 + age), ages)
```

```ansi
predictor(@formula(logit(p) ~ 1 + age), 3 rows)
```

`coefnames` says what each coefficient is.

```julia
coefnames(p)
```

```ansi
(coef = ["age: adult", "age: old"],)
```

Each compares an age with a child, and `coef` has a number for each. `intercept` is the risk for a child, on the logit scale.

```julia
risk = p((intercept = logit(0.01), coef = [1.5, 3.5]))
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
