# # [Effects over time](@id series)
#
# This page is for anyone whose effects change from week to week, such as a reproduction number R.
# It assumes you have read [Effects of groups](@ref groups).
#
# ## A random walk
#
# `rw(week)` adds a random walk to a formula.
# [ComposableTimeSeries](https://github.com/EpiAware/ComposableTimeSeries.jl) provides it, so it has to be loaded.

using ComposableFormulas, StatsModels, ComposableTimeSeries
using DataFramesMeta, AlgebraOfGraphics, CairoMakie
using StableRNGs: StableRNG

weeks = DataFrame(week = 1:30)
R = effects(@formula(log(R) ~ 1 + rw(week)), weeks)

# The walk has the parameters `σ`, the size of a step, and `z`, a number for each week.
# In a [fit](@ref fitting) both are estimated, with a standard normal prior on `z`.

z = randn(StableRNG(3), 30)
walks = mapreduce(vcat, [0.02, 0.1]) do σ
    θ = (fixed = [log(1.2)], rw_week = (; σ, z))
    @transform(weeks, :R = R(θ), :σ = "σ = $σ")
end
draw(
    data(walks) * mapping(:week => "Week", :R; color = :σ => "Step") *
        visual(Lines, linewidth = 2)
)

# A larger `σ` lets R move further from week to week.
# A series is centred on its own average, so both have the same average on the log scale, set by the intercept.
#
# ## Other series
#
# `ar(week)` drifts back to its average, `arima(week, 1, 1, 0)` keeps its direction for a while, `ets(week)` has a level and a trend that both change, and `gp(week)` is a smooth curve.
# Only the formula changes.

formulas = [
    "ar" => @formula(log(R) ~ 1 + ar(week)),
    "arima" => @formula(log(R) ~ 1 + arima(week, 1, 1, 0)),
    "ets" => @formula(log(R) ~ 1 + ets(week)),
    "gp" => @formula(log(R) ~ 1 + gp(week)),
]
parameters = [
    (; ar_week = (φ = [0.8], σ = 0.1, z)),
    (; arima_week = (σ = 0.03, φ = [0.8], z)),
    (; ets_week = (α = 0.5, β = 0.1, σ = 0.1, z)),
    (; gp_week = (ℓ = 6.0, σ = 0.3, β = z)),
]
series = mapreduce(vcat, formulas, parameters) do (name, formula), θ
    R = effects(formula, weeks)
    @transform(weeks, :R = R(merge((; fixed = [log(1.2)]), θ)), :term = name)
end
draw(
    data(series) * mapping(:week => "Week", :R; layout = :term) *
        visual(Lines, linewidth = 2);
    figure = (; size = (800, 500))
)

# All four use the same random numbers, and differ only in how one week depends on those before.
# [`block`](@ref ComposableFormulas.block) adds any other model from ComposableTimeSeries as a term, with one line.
#
# ## A series in each group
#
# A second column gives each of its groups a series, here one for each age.
# They share `σ`, and `z` has a row for each age.

ages = DataFrame(
    [(; week, age) for week in 1:30 for age in ["Child", "Adult", "Old"]]
)
R_age = effects(@formula(log(R) ~ 1 + age + rw(week, age)), ages)
θ_age = (
    fixed = [log(1.5), log(0.8), log(0.5)],
    rw_week_age = (σ = 0.07, z = randn(StableRNG(5), 3, 30)),
)
draw(
    data(@transform(ages, :R = R_age(θ_age))) *
        mapping(
        :week => "Week", :R;
        color = :age => sorter("Child", "Adult", "Old") => "Age"
    ) * visual(Lines, linewidth = 2)
)

# Each age has its own path around its own average.
#
# ## Looking ahead
#
# A series covers the weeks in `levels`, which is the table unless you give another.
# Include the weeks to come, fit to the weeks seen, and read the same chain back for all of them.

seen = weeks[1:25, :]
fitted = effects(@formula(log(R) ~ 1 + rw(week)), seen; levels = weeks)
ahead = effects(fitted, weeks)

# `fitted` gives R for the 25 weeks with data, and `ahead` for all 30, with the same parameters.
#
# ## Steps
#
# The time can be a number or a date.
# Its smallest gap is one step, and a week without a row still counts as one.
