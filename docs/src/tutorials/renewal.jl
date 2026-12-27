# # [From a formula to infections](@id renewal)
#
# This page is for anyone who wants infections in several places, with a reproduction number R that differs between them.
# It assumes you have read [Effects of groups](@ref groups), and ends in a renewal model for two places.
#
# ## R for each place and day
#
# In a *renewal model* the infections on a day come from those on earlier days.
# The generation time weights the earlier days, and R multiplies the result.
# It takes R as a matrix, with a row for each place and a column for each day.
# `by` arranges the numbers of a formula in that way.

using ComposableFormulas: effects
using StatsModels
using DataFramesMeta, AlgebraOfGraphics, CairoMakie

days = 1:60
table = DataFrame([(; place, day) for day in days for place in ["North", "South"]])
R = effects(@formula(log(R) ~ 1 + place * day), table; by = (:place, :day))
coefnames(R).fixed

# R starts at 1.4 in the North and 1.7 in the South, and falls by 0.5% and 1.2% a day.

θ = (; fixed = [log(1.4), log(1.7 / 1.4), -0.005, -0.007])
size(R(θ))

# There are 2 places and 60 days, whatever the order of the rows in the table.
# Without `by` the result would be one vector of 120 numbers, which a renewal model would read as 120 days of one place.
#
# ## The infections
#
# [ReproductionNumber](https://github.com/EpiAware/ReproductionNumber.jl) turns R into infections, here with a generation time of 5 days on average.
# CensoredDistributions works out its share on each whole day.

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

# R in the South falls below 1 after about 44 days, and infections there stop growing at about the same time.
# In the North R stays above 1, and infections keep growing.
#
# To estimate the effects from data, put the renewal inside the likelihood of [a fit](@ref fitting), which gets the same matrix.
