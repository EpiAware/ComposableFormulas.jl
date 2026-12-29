# From a formula to infections

This page is for anyone who wants infections in several places, with a reproduction number R that differs between them. It assumes you have read [Effects of groups](/tutorials/groups#groups), and fits a renewal model for two places. The code on this page uses these packages:

```julia
using Pkg
Pkg.add([
    PackageSpec(url = "https://github.com/EpiAware/ComposableFormulas.jl"),
    PackageSpec(url = "https://github.com/EpiAware/DistributionsInference.jl", rev = "18ba246b3da2202d4c08a44c20949eb6c58a4413"),
    PackageSpec(url = "https://github.com/EpiAware/ReproductionNumber.jl", rev = "8a0301a4831c9a8d8531d9e946717243dcedf9b0"),
    PackageSpec(url = "https://github.com/EpiAware/CensoredDistributions.jl", rev = "3cd1b98028d89def103056714a21d01f64252950"),
])
Pkg.add([
    "StatsModels", "Distributions", "DataFramesMeta", "AlgebraOfGraphics",
    "CairoMakie", "StableRNGs", "Wren", "ForwardDiff"
])
```

## R for each place and day

In a _renewal model_ the infections on a day come from those on earlier days. The generation time weights the earlier days, and R multiplies the result. It takes R as a matrix, with a row for each place and a column for each day. `by` arranges the numbers of a formula in that way.

```julia
using ComposableFormulas: predictor
using StatsModels
using DataFramesMeta, AlgebraOfGraphics, CairoMakie

days = 1:60
table = DataFrame([(; place, day) for day in days for place in ["North", "South"]])
R = predictor(@formula(log(R) ~ 1 + place * day), table; by = (:place, :day))
coefnames(R).coef
```

```
3-element Vector{String}:
 "place: South"
 "day"
 "place: South & day"
```

R starts at 1.4 in the North and 1.7 in the South, and falls by 0.5% and 1.2% a day.

```julia
θ = (intercept = log(1.4), coef = [log(1.7 / 1.4), -0.005, -0.007])
size(R(θ))
```

```
(2, 60)
```

There are 2 places and 60 days, whatever the order of the rows in the table. Without `by` the result would be one vector of 120 numbers, which a renewal model would read as 120 days of one place.

Groups can be more than one column, such as each age in each place. Give `by` a table with a row for each of them, and the matrix has a row for each in that order:

```julia
groups = [(; age, place) for place in ["North", "South"] for age in ["Child", "Adult"]]
by_group = predictor(
    @formula(log(R) ~ 1 + age + place),
    [(; group..., day) for day in days for group in groups]; by = (groups, :day)
)
size(by_group((intercept = 0.2, coef = [-0.1, 0.1])))
```

```
(4, 60)
```

There are 4 groups and 60 days. A group can be left out of the table, if nobody is in it.

## The infections

[ReproductionNumber](https://reproductionnumber.epiaware.org/dev/) turns R into infections, here with a generation time of 5 days on average. CensoredDistributions works out its share on each whole day.

```julia
using ReproductionNumber, CensoredDistributions, Distributions
using ReproductionNumber: Incidence

infections = reproduction_number(
    Incidence(Gamma(2.5, 2.0)), R(θ); seed = 10.0
)

long(x, name) = DataFrame(
    value = vec(x), place = repeat(["North", "South"], length(days)),
    day = repeat(days; inner = 2), quantity = name
)
draw(
    data(vcat(long(R(θ), "R"), long(infections, "Infections"))) *
        mapping(
        :day => "Day", :value => "";
        color = :place => "Place", row = :quantity => sorter("R", "Infections")
    ) * visual(Lines, linewidth = 2);
    facet = (; linkyaxes = :none), figure = (; size = (700, 500))
)
```

R in the South falls below 1 after about 44 days, and infections there stop growing at about the same time. In the North R stays above 1, and infections keep growing.

## The effects from cases

With cases in place of a known R, the effects can be estimated. We draw cases from the infections above, with a mean equal to the number of infections on each day.

```julia
using StableRNGs: StableRNG

cases = rand.(StableRNG(1), Poisson.(infections));
```

A slope for each day adds up over 60 days, so its prior is narrow.

```julia
R = predictor(
    @formula(log(R) ~ 1 + place * day), table; by = (:place, :day),
    priors = (;
        intercept = Normal(0, 0.5),
        coef = [Normal(0, 0.5), Normal(0, 0.02), Normal(0, 0.02)],
    )
);
```

[InferenceAdapters](https://distributionsinference.epiaware.org/dev/) turns the formula into a part of a larger model. In a Wren model `r = R ~ part` draws the effects from their priors and gives R as the same matrix. The number of infections at the start is another unknown.

```julia
using InferenceAdapters: from_inference, to_wren
using Wren, ForwardDiff

@wren function epidemic(part, cases)
    r = R ~ part
    seed ~ LogNormal(log(10), 0.5)
    infections = reproduction_number(Incidence(Gamma(2.5, 2.0)), r; seed)
    @addloglikelihood sum(logpdf.(Poisson.(infections), cases))
end

chain = Wren.nuts(
    StableRNG(2), epidemic(to_wren(R), cases), 1000, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
);
```

`prefix` is the name that the model gave the part, and `from_inference` gives R for every draw.

```julia
draws = from_inference(R, chain; prefix = :R, each = true)
middle(p) = [quantile(getindex.(draws, i), p) for i in eachindex(draws[1])]
fitted = @transform(
    long(R(θ), "R"), :lower = middle(0.05), :upper = middle(0.95)
)
draw(
    data(fitted) * (
        mapping(:day => "Day", :lower, :upper; color = :place => "Place") *
            visual(Band; alpha = 0.4) +
            mapping(:day => "Day", :value => "R"; color = :place => "Place") *
            visual(Lines; linestyle = :dash)
    ); axis = (; ylabel = "R")
)
```

The bands hold 90% of the draws, and the dashed lines are the R that the cases came from. `to_turing(R)` gives the same part for a Turing model.
