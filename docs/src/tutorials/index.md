# [Tutorials](@id tutorials)

## A first example

The risk of death rises with age.
`effects` turns that sentence, written as a formula, into a function that gives a risk for each row of a table.

```@example first
using ComposableFormulas, StatsModels

ages = [(; age) for age in (:child, :adult, :old)]
p = effects(@formula(logit(p) ~ 1 + age), ages)
```

`coefnames` says what each parameter is.
The first is the risk for a child, on the logit scale, and the others compare each age with a child.

```@example first
coefnames(p)
```

```@example first
risk = p((; fixed = [logit(0.01), 1.5, 3.5]))
round.(risk; digits = 3)
```

The effects add up on the logit scale, so the risks stay between 0 and 1.

## Where to go next

- [Effects of groups](@ref groups) covers each kind of term, with a plot for each.
- [Effects over time](@ref series) covers random walks, autoregressions and smooth curves.
- [Fitting a formula](@ref fitting) estimates the effects from data.
- Full interface: [Public API](@ref public-api).
- Problems and questions: open an issue on the [GitHub repository](https://github.com/EpiAware/ComposableFormulas.jl).
