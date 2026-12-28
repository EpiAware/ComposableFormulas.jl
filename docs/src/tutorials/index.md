# [Tutorials](@id tutorials)

## A first example

The risk of death rises with age.
`effects` turns that sentence, written as a formula, into a function that gives a risk for each row of a table.

```@example first
using ComposableFormulas: effects, logit
using StatsModels

ages = [(; age) for age in (:child, :adult, :old)]
p = effects(@formula(logit(p) ~ 1 + age), ages)
```

`coefnames` says what each parameter is.

```@example first
coefnames(p)
```

The first is the risk for a child, on the logit scale, and the others compare each age with a child.
`fixed` has a number for each.

```@example first
risk = p((; fixed = [logit(0.01), 1.5, 3.5]))
round.(risk; digits = 3)
```

These are the risks for a child, an adult and an older person.
The effects add up on the logit scale, so they stay between 0 and 1.

## Where to go next

- [Effects of groups](@ref groups) covers each kind of term, with a plot for each.
- [Fitting a formula](@ref fitting) estimates the effects from data.
- [From a formula to infections](@ref renewal) fits a renewal model for two places.
- [Formulas in a patient pathway](@ref pathway) fits formulas for the delay and the risk of death of each patient.
- [Settings that differ between groups](@ref separate) gives each place a `σ` of its own, or lets places inform each other.
- [If you know brms or lme4](@ref brms) puts their formulas beside the ones here.
- Full interface: [Public API](@ref public-api).
- Problems and questions: open an issue on the [GitHub repository](https://github.com/EpiAware/ComposableFormulas.jl).
