# ComposableFormulas

Write a formula over a table to make any number in a model depend on age, place and other groups.

## Why ComposableFormulas?
- Write "effects of age and place" once, and use it for a reproduction number, a delay or a risk of death.

- Get back a function from parameters to one number for each row, which goes wherever a model takes a number.

- Change the effects by changing the formula, and leave the model around it as it is.

- Work with any Tables.jl table, and with any package that fits a function.

## Installation

With Julia 1.12 or later:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableFormulas.jl")
```

The example below also uses StatsModels for `@formula`, and AlgebraOfGraphics and CairoMakie for the plot:

```julia
Pkg.add(["StatsModels", "AlgebraOfGraphics", "CairoMakie"])
```

## Getting started

The [tutorials](/tutorials/index#tutorials) walk through each kind of term.

Here the reproduction number R depends on age, and differs between places. `predictor` reads the formula and the table, and returns a function.

```julia
using ComposableFormulas: predictor
using StatsModels

people = [(; age, place) for place in (:north, :south) for age in (:child, :adult, :old)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)

coefnames(R)    # what each coefficient is
```

```ansi
(coef = ["age: adult", "age: old"], place = [:north, :south])
```

`intercept` is a child, `coef` compares each other age with that, and `place` has `σ`, how much places differ, and `z`, one number for each place. The left side, `log(R)`, says that the effects add up on the log scale.

```julia
θ = (intercept = log(1.5), coef = [log(0.8), log(0.5)], place = (σ = 0.2, z = [-1.0, 1.0]))

R(θ)    # R for each row of `people`, from 0.61 to 1.83
```

```ansi
6-element Vector{Float64}:
 1.2280961296169728
 0.9824769036935783
 0.6140480648084864
 1.8321041372402547
 1.465683309792204
 0.9160520686201274
```

`priors(R)`, from `using ComposableFormulas: priors`, gives a prior for each parameter, and needs the Distributions package loaded. [InferenceAdapters](https://distributionsinference.epiaware.org/dev/) then fits the formula with Wren or Turing, as the fitting tutorial in the documentation shows.

A bar for each row, with [AlgebraOfGraphics](https://aog.makie.org/stable/), shows that age has the same effect in both places:

```julia
using AlgebraOfGraphics, CairoMakie

rows = (age = [p.age for p in people], place = [p.place for p in people], R = R(θ))
draw(
    data(rows) * mapping(:age => sorter(:child, :adult, :old), :R; color = :place, dodge = :place) *
        visual(BarPlot)
)
```

![](akixrhr.png){width=600px height=450px}

## Related packages
- [ComposableTimeSeries.jl](https://composabletimeseries.epiaware.org/dev/) has random walks, autoregressions and other series that can be a term in a formula.

- [ReproductionNumber.jl](https://reproductionnumber.epiaware.org/dev/) turns an R for each group and day into infections.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/) scores delays, whose parameters can come from a formula.

- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/) builds pathways, whose delays and risks can come from a formula.

- [InferenceAdapters.jl](https://distributionsinference.epiaware.org/dev/) fits the effects to data.

- [StatsModels.jl](https://juliastats.org/StatsModels.jl/stable/) provides `@formula` and the coding of groups.

## Where to learn more
- [GitHub Repository](https://github.com/EpiAware/ComposableFormulas.jl)

## Contributors

Thanks to everyone who has contributed.

      Sam Abbott💻

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableFormulas.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableFormulas in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableFormulas.jl).

## Code of conduct

Please note that the ComposableFormulas project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
