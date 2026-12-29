# Settings that differ between groups

This page is for anyone with a series in each place, some of which change faster than others. It assumes you have read [Effects of groups](/tutorials/groups#groups) and [Fitting a formula](/tutorials/fitting#fitting). The code on this page uses these packages:

```julia
using Pkg
Pkg.add([
    PackageSpec(url = "https://github.com/EpiAware/ComposableFormulas.jl"),
    PackageSpec(url = "https://github.com/EpiAware/DistributionsInference.jl", rev = "18ba246b3da2202d4c08a44c20949eb6c58a4413"),
])
Pkg.add([
    "StatsModels", "Distributions", "DataFramesMeta", "AlgebraOfGraphics",
    "CairoMakie", "StableRNGs", "Wren", "Mooncake"
])
```

## A walk in each place

In a random walk, `σ` is the size of the daily steps. This is a small one, made as in [Add a term from your own package](/how-to/new-term#new-term). [ComposableTimeSeries](https://composabletimeseries.epiaware.org/dev/) has ready-made models, and its page "Series in a formula using ComposableFormulas" uses them as terms.

```julia
using ComposableFormulas: ComposableFormulas, Parameter, predictor
using StatsModels, Distributions
using DataFramesMeta, AlgebraOfGraphics, CairoMakie
using StableRNGs: StableRNG

struct Walk end
struct WalkTerm
    group::Symbol
    places::Vector
    days::Int
    separate::Bool
end
ComposableFormulas.read_term(
    ::Walk, columns, data, known, group; separate = ()
) = WalkTerm(
    group, unique(known[group]), maximum(known[only(columns)]),
    !isempty(separate)
)
ComposableFormulas.parameters(w::WalkTerm) = (
    σ = w.separate ? Parameter(length(w.places); lower = 0) :
        Parameter(; lower = 0),
    z = Parameter(length(w.places), w.days),
)
ComposableFormulas.at_rows(w::WalkTerm, data) =
    CartesianIndex.(Int.(indexin(data[w.group], w.places)), data.day)
ComposableFormulas.row_effects(at::Vector{<:CartesianIndex}, θ) =
    cumsum(θ.σ .* θ.z; dims = 2)[at];
```

A formula can now have a walk for each place, whose steps have one `σ` or one for each place.

## Three ways to set `σ`

| `separate`                                                       | `σ`                                                       |
|:---------------------------------------------------------------- |:--------------------------------------------------------- |
| not given                                                        | One for all places                                        |
| `(; growth_place = :σ)`                                          | One for each place, and none tells anything about another |
| `(; growth_place = (; σ = @formula(log(σ) ~ 1 + (1 \| place))))` | One for each place, and places are similar to each other  |

The last is _partial pooling_, and its formula has a row for each place. It can have any term that a formula can, such as `region` if each place is in one region.

```julia
growth = Walk()
model = @formula(log(R) ~ 1 + (growth(day) | place))
pooled = (; growth_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))));
```

`model` is the same in all three, and `pooled` is the `separate` of the last one.

## Places with few days

We draw counts for 8 places, where the first four have 20 days and the others fewer. The last has none, and is only in `levels`.

```julia
days = [20, 20, 20, 20, 10, 5, 3, 0]
places = ["$p ($n)" for (p, n) in zip('A':'H', days)]
rows(days) = DataFrame(
    [(; place, day) for (place, n) in zip(places, days) for day in 1:n]
)
levels = rows(fill(20, 8))
table = rows(days)

rng = StableRNG(1)
σ = exp.(log(0.2) .+ 0.4 .* randn(rng, 8))
truth = predictor(model, table; levels, separate = (; growth_place = :σ))
counts = rand.(
    rng, Poisson.(
        truth(
            (intercept = 2.5, growth_place = (; σ, z = randn(rng, 8, 20)))
        )
    )
);
```

`counts` has a count for each of the 98 rows of `table`. We fit both kinds of separate `σ` to the same counts.

```julia
using InferenceAdapters: to_parameters, to_wren
using Wren, Mooncake

loglik(R, counts) = sum(logpdf.(Poisson.(R; check_args = false), counts))
function fit(separate)
    E = predictor(model, table; levels, separate)
    chain = Wren.nuts(
        StableRNG(2), to_wren(E, counts; loglik), 500, 1;
        adtype = Wren.DI.AutoMooncake(), progress = false
    )
    return to_parameters(E, chain)
end
alone = fit((; growth_place = :σ))
similar_places = fit(pooled);
```

The chain of the pooled fit has the parameters of the formula for `σ`. `growth_place.σ.intercept` is its intercept, and `growth_place.σ.place.σ` how much places differ in it.

```julia
keys(similar_places)
```

```
(:intercept, Symbol("growth_place.σ.intercept"), Symbol("growth_place.σ.place.σ"), Symbol("growth_place.σ.place.z"), Symbol("growth_place.z"))
```

From these we get the `σ` of each place.

```julia
σ_alone = reduce(hcat, alone[Symbol("growth_place.σ")])
σ_pooled = mapreduce(
    (a, b, z) -> exp.(only(a) .+ b .* z), hcat,
    similar_places[Symbol("growth_place.σ.intercept")],
    similar_places[Symbol("growth_place.σ.place.σ")],
    similar_places[Symbol("growth_place.σ.place.z")]
)
summary(draws, kind) = DataFrame(;
    place = places, truth = σ, kind,
    lower = quantile.(eachrow(draws), 0.05),
    upper = quantile.(eachrow(draws), 0.95)
)
draw(
    data(
        vcat(summary(σ_alone, "Separate"), summary(σ_pooled, "Partially pooled"))
    ) * mapping(:place => "Place (days with data)") * (
        mapping(:lower, :upper; color = :kind => "", dodge_x = :kind) *
            visual(Rangebars; linewidth = 6) +
            mapping(:truth) * visual(Scatter; marker = :xcross, color = :black)
    ), scales(DodgeX = (; width = 0.5));
    axis = (; ylabel = "σ"), figure = (; size = (800, 400))
)
```

The bars are 90% intervals, and the crosses the `σ` that drew the counts. With separate `σ` a place with few days has little to go on, and one with none only its prior. With partial pooling these places learn from the others, and their intervals are narrower.
