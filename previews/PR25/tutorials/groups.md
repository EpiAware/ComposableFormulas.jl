# Effects of groups

This page is for anyone who needs a number in a model, such as a reproduction number R, to depend on who and where people are. It assumes you can load a table in Julia, and nothing about formulas. The code on this page uses these packages:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/ComposableFormulas.jl")
Pkg.add(["StatsModels", "DataFramesMeta", "AlgebraOfGraphics", "CairoMakie"])
```

## A table and a formula

Each row of the table is an age and a place, and the formula gives a number for each row. Any Tables.jl table works, such as a `DataFrame`.

```julia
using ComposableFormulas: predictor
using StatsModels
using DataFramesMeta, AlgebraOfGraphics, CairoMakie

people = DataFrame(
    [
        (; age, place) for place in ["North", "South", "West", "East"]
            for age in ["Child", "Adult", "Old"]
    ]
)

by_age = sorter("Child", "Adult", "Old")
bars(df) = draw(
    data(df) * mapping(:age => by_age => "Age", :R; col = :place) *
        visual(BarPlot);
    figure = (; size = (800, 300))
);
```

`people` has 12 rows, and `bars` will plot a number for each of them.

## Intercept and coefficients

The function on the left side is the _link_, the scale on which the effects add up. With `log(R)` that is the log scale, so each effect multiplies R. A column that is not numbers, such as age, puts the rows into groups. The first group is the one the others are compared with, and its value is the intercept.

```julia
R = predictor(@formula(log(R) ~ 1 + age), people)
coefnames(R)
```

```ansi
(coef = ["age: Adult", "age: Old"],)
```

`coef` has a number for each of these names, and `intercept` is the first age, on the log scale. Here R is 1.5 for a child, and adults and older people have 0.8 and 0.5 times that.

```julia
intercept, coef = log(1.5), [log(0.8), log(0.5)]
bars(@transform(people, :R = R((; intercept, coef))))
```

![](oymzmpj.png){width=800px height=300px}

Every place has the same three bars, as the formula does not mention place.

## Groups that are similar to each other

`(1 | place)` gives each place its own effect, `σ * z`. `z` has a number for each place, and `σ` is how much places differ. In a [fit](/tutorials/fitting#fitting) `z` has a standard normal prior, which makes places similar to each other, and `σ` is learnt from the data. When the groups are branches of a [ComposedDistributions](https://composeddistributions.epiaware.org/dev/) tree and not rows of a table, its `pool` does the same.

```julia
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)
z = [-1.0, 0.5, 1.5, 0.0]
spread = mapreduce(vcat, [0.0, 0.2, 0.5]) do σ
    @transform(people, :R = R((; intercept, coef, place = (; σ, z))), :σ = "σ = $σ")
end
draw(
    data(spread) *
        mapping(
        :place => "Place", :R; color = :age => by_age => "Age", col = :σ
    ) * visual(Scatter);
    figure = (; size = (800, 350))
)
```

![](fjxxfnr.png){width=800px height=350px}

With `σ` at 0 places are the same, and they move apart as it grows.

## Interactions

`0 + age & place` gives every pair of an age and a place a parameter of its own. `age * place` fits the same thing, as differences from the first pair.

```julia
interaction = predictor(@formula(log(R) ~ 0 + age & place), people)
R_pair = [1.5, 1.2, 0.7, 1.5, 0.6, 0.5, 1.0, 1.2, 0.4, 0.8, 0.8, 0.8]
bars(@transform(people, :R = interaction((; coef = log.(R_pair)))))
```

![](ttgxsic.png){width=800px height=300px}

Each bar is free, which needs enough data for every pair. `(1 | age & place)` instead makes the pairs similar to each other, with the parameters `age_place = (σ, z)`.

## Slopes

A column of numbers has a slope. `(week | place)` gives each place a slope of its own, and `(1 | place)` an intercept of its own.

```julia
weeks = DataFrame(
    [(; place, week) for place in ["North", "South", "West"] for week in 0:12]
)
trend = predictor(
    @formula(log(R) ~ 1 + week + (1 | place) + (week | place)), weeks
)
θ = (
    intercept = log(1.5), coef = [-0.04], place = (σ = 0.2, z = [-1.0, 0.0, 1.0]),
    week_place = (σ = 0.03, z = [1.0, 0.0, -1.0]),
)
draw(
    data(@transform(weeks, :R = trend(θ))) *
        mapping(:week => "Week", :R; color = :place => "Place") *
        visual(Lines, linewidth = 2)
)
```

![](tvebrxa.png){width=600px height=450px}

R falls everywhere, and fastest in the West, where it starts highest. The intercepts and the slopes are independent, unlike `(1 + week | place)` in lme4.

## Counts from populations of different sizes

A larger population has more cases at the same rate. `offset(log(population))` adds the log of the population to each row, with no parameter to estimate. Without `offset`, `log(population)` would be a column of numbers with a slope.

```julia
using ComposableFormulas: offset

towns = DataFrame(
    [
        (; age, population) for population in 1000:1000:10_000
            for age in ["Child", "Adult", "Old"]
    ]
)
cases = predictor(@formula(log(cases) ~ 1 + age + offset(log(population))), towns)
rates = (intercept = log(0.002), coef = [log(1.5), log(3)])
draw(
    data(@transform(towns, :cases = cases(rates))) *
        mapping(
        :population => "Population", :cases => "Expected cases";
        color = :age => by_age => "Age"
    ) * visual(Lines; linewidth = 2)
)
```

![](ljdihyi.png){width=600px height=450px}

Cases double when the population does, and the effects of age are on the rate for each person.

## Other rows

A line list has a row for each person, and the results are wanted for each age and place. `levels` holds every age and place, including those of nobody in the line list.

```julia
linelist = DataFrame(
    age = ["Old", "Child", "Old"], place = ["West", "North", "North"]
)
delay = predictor(
    @formula(mu ~ 1 + age + (1 | place)), linelist; levels = people
)
θ_delay = (intercept = 1.0, coef = [0.2, 0.5], place = (σ = 0.3, z))
delay(θ_delay)
```

```ansi
3-element Vector{Float64}:
 1.95
 0.7
 1.2
```

These are the three people, and `mu` is the log of the median delay. `predictor(delay, people)` gives the delay for every age and place, and takes the same parameters.

```julia
by_group = predictor(delay, people)
draw(
    data(@transform(people, :median = exp.(by_group(θ_delay)))) *
        mapping(
        :place => "Place", :median => "Median delay (days)";
        color = :age => by_age => "Age"
    ) * visual(Scatter)
)
```

![](knpmwbx.png){width=600px height=450px}

Every age and place has a delay, including those of nobody in the line list.
