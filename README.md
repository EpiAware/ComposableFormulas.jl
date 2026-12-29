# ComposableFormulas <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="ComposableFormulas logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://composableformulas.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://composableformulas.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/ComposableFormulas.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableFormulas.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/ComposableFormulas.jl) [![AD](https://github.com/EpiAware/ComposableFormulas.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableFormulas.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FComposableFormulas&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/ComposableFormulas) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FComposableFormulas&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/ComposableFormulas) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/ComposableFormulas.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/ComposableFormulas.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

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

The [tutorials](https://composableformulas.epiaware.org/dev/tutorials/) walk through each kind of term.

Here the reproduction number R depends on age, and differs between places.
`predictor` reads the formula and the table, and returns a function.

```julia
using ComposableFormulas: predictor
using StatsModels

people = [(; age, place) for place in (:north, :south) for age in (:child, :adult, :old)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)

coefnames(R)    # what each coefficient is
```

`intercept` is a child, `coef` compares each other age with that, and `place` has `σ`, how much places differ, and `z`, one number for each place.
The left side, `log(R)`, says that the effects add up on the log scale.

```julia
θ = (intercept = log(1.5), coef = [log(0.8), log(0.5)], place = (σ = 0.2, z = [-1.0, 1.0]))

R(θ)    # R for each row of `people`, from 0.61 to 1.83
```

`priors(R)`, from `using ComposableFormulas: priors`, gives a prior for each parameter, and needs the Distributions package loaded.
[InferenceAdapters](https://distributionsinference.epiaware.org/dev/) then fits the formula with Wren or Turing, as the fitting tutorial in the documentation shows.

A bar for each row, with [AlgebraOfGraphics](https://aog.makie.org/stable/), shows that age has the same effect in both places:

```julia
using AlgebraOfGraphics, CairoMakie

rows = (age = [p.age for p in people], place = [p.place for p in people], R = R(θ))
draw(
    data(rows) * mapping(:age => sorter(:child, :adult, :old), :R; color = :place, dodge = :place) *
        visual(BarPlot)
)
```

![R for each age and place](docs/src/assets/readme-effects.png)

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

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/seabbs"><img src="https://avatars.githubusercontent.com/u/20317649?v=4" width="100px;" alt="Sam Abbott"/><br /><sub><b>Sam Abbott</b></sub></a><br /><a href="https://github.com/EpiAware/ComposableFormulas.jl/commits?author=seabbs" title="code">💻</a></td>
    </tr>
  </tbody>
</table>
<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableFormulas.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableFormulas in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableFormulas.jl).

## Code of conduct

Please note that the ComposableFormulas project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
