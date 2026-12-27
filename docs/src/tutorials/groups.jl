# # [Effects of groups](@id groups)
#
# This page is for anyone who needs a number in a model, such as a reproduction number R, to depend on who and where people are.
# It assumes you can load a table in Julia, and nothing about formulas.
#
# ## A table and a formula
#
# Each row of the table is one group of people.
# Any Tables.jl table works, such as a `DataFrame`.

using ComposableFormulas, StatsModels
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

# ## Fixed effects
#
# With `log(R)` on the left, the effects add up on the log scale, so each one multiplies R.
# The first value of a group is the one the others are compared with.

R = effects(@formula(log(R) ~ 1 + age), people)
coefnames(R)

# Here R is 1.5 for a child, and adults and older people have 0.8 and 0.5 times that.

fixed = [log(1.5), log(0.8), log(0.5)]
bars(@transform(people, :R = R((; fixed))))

# Every place has the same three bars, as the formula does not mention place.
#
# ## Groups that are similar to each other
#
# `(1 | place)` gives each place its own effect, `σ * z`.
# `z` has a number for each place, and `σ` is how much places differ.
# In a [fit](@ref fitting) `z` has a standard normal prior, which makes places similar to each other, and `σ` is learnt from the data.

R = effects(@formula(log(R) ~ 1 + age + (1 | place)), people)
z = [-1.0, 0.5, 1.5, 0.0]
spread = mapreduce(vcat, [0.0, 0.2, 0.5]) do σ
    @transform(people, :R = R((; fixed, place = (; σ, z))), :σ = "σ = $σ")
end
draw(
    data(spread) *
        mapping(
        :place => "Place", :R; color = :age => by_age => "Age", col = :σ
    ) * visual(Scatter);
    figure = (; size = (800, 350))
)

# With `σ` at 0 places are the same, and they move apart as it grows.
#
# ## Interactions
#
# `0 + age & place` gives every pair of an age and a place a parameter of its own.
# `age * place` fits the same thing, as differences from the first pair.

interaction = effects(@formula(log(R) ~ 0 + age & place), people)
R_pair = [1.5, 1.2, 0.7, 1.5, 0.6, 0.5, 1.0, 1.2, 0.4, 0.8, 0.8, 0.8]
bars(@transform(people, :R = interaction((; fixed = log.(R_pair)))))

# Each bar is free, which needs enough data for every pair.
#
# ## Slopes
#
# A column of numbers has a slope.
# `(week | place)` gives each place a slope of its own, and `(1 | place)` its own level.

weeks = DataFrame(
    [(; place, week) for place in ["North", "South", "West"] for week in 0:12]
)
trend = effects(
    @formula(log(R) ~ 1 + week + (1 | place) + (week | place)), weeks
)
θ = (
    fixed = [log(1.5), -0.04], place = (σ = 0.2, z = [-1.0, 0.0, 1.0]),
    week_place = (σ = 0.03, z = [1.0, 0.0, -1.0]),
)
draw(
    data(@transform(weeks, :R = trend(θ))) *
        mapping(:week => "Week", :R; color = :place => "Place") *
        visual(Lines, linewidth = 2)
)

# R falls everywhere, and fastest in the West, where it starts highest.
# The levels and the slopes are independent, unlike `(1 + week | place)` in lme4.
#
# ## Other rows
#
# A line list has a row for each person, and the results are wanted for each group.
# `levels` holds every group, so that one with nobody in it keeps its place.

linelist = DataFrame(
    age = ["Old", "Child", "Old"], place = ["West", "North", "North"]
)
delay = effects(
    @formula(mu ~ 1 + age + (1 | place)), linelist; levels = people
)
θ_delay = (fixed = [1.0, 0.2, 0.5], place = (σ = 0.3, z))
delay(θ_delay)

# `effects(delay, people)` is the same effects with a row for each group, and takes the same parameters.
# `mu` is the log of the median delay.

by_group = effects(delay, people)
draw(
    data(@transform(people, :median = exp.(by_group(θ_delay)))) *
        mapping(
        :place => "Place", :median => "Median delay (days)";
        color = :age => by_age => "Age"
    ) * visual(Scatter)
)

# Every group has a delay, including those with nobody in the line list.
#
# ## Gradients with Enzyme
#
# A function that holds effects in a local variable needs `AutoEnzyme(; function_annotation = Enzyme.Const)`, as one that holds any other array does.
