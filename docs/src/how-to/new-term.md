# [Add a term from your own package](@id new-term)

This page is for package authors who want their model to work inside a formula, as in `trend(week)`.
You need a Julia type for the model.
To use terms that exist already, see [Effects of groups](@ref groups).

## The whole of a term

Here a random walk becomes a term.
The user makes the model beside the formula, and calls it on a column.

```@example term
using ComposableFormulas: ComposableFormulas, Parameter, effects
using StatsModels

struct Walk end        # the model

struct WalkTerm        # how the model reads a table
    column::Symbol
    days::UnitRange{Int}
end

ComposableFormulas.read_term(::Walk, columns, data, known) =
    WalkTerm(only(columns), UnitRange(extrema(known[only(columns)])...))
ComposableFormulas.parameters(w::WalkTerm) =
    (σ = Parameter(; lower = 0), z = Parameter(length(w.days)))
function ComposableFormulas.at_rows(w::WalkTerm, data)
    issubset(data[w.column], w.days) ||
        throw(ArgumentError("`$(w.column)` has to be in $(w.days)"))
    return Int.(data[w.column] .- first(w.days) .+ 1)
end
ComposableFormulas.row_effects(day::Vector{Int}, θ) = cumsum(θ.σ .* θ.z)[day]
nothing # hide
```

A formula can now hold it.

```@example term
trend = Walk()
R = effects(@formula(log(R) ~ 1 + trend(day)), [(; day) for day in 1:5])
R((fixed = [0.0], trend = (σ = 0.1, z = [0, 1, 1, -1, 2])))
```

The name `trend` is the one the user chose, and labels the parameters.

## What each function does

| Function | Gives |
|:--|:--|
| [`read_term`](@ref ComposableFormulas.read_term) | Your own object, with the names, steps and groups that the term covers |
| [`parameters`](@ref ComposableFormulas.parameters) | The size and range of each parameter |
| [`at_rows`](@ref ComposableFormulas.at_rows) | What the values need for the rows of a table |
| [`row_effects`](@ref ComposableFormulas.row_effects) | The effect in each row |
| [`labels`](@ref ComposableFormulas.labels) | What `coefnames` says, if the names of the parameters are not enough |

The checks on sizes, the priors, the parameters held fixed and the fit all come from `parameters`.

```@example term
using Distributions
ComposableFormulas.priors(R).trend.σ
```

This is half of a normal distribution, as `σ` cannot go below 0.
Give `Parameter` a `prior` where the range does not lead to a good one.

Call the standard draws of a term `z`.
In a term without one, any array that can take any value is taken as drawn from its prior.
A fit without priors refuses a formula with such draws, as the data alone cannot say what the steps are.

## What `at_rows` returns

Hold numbers in arrays, and not as single `Float64` fields.
Enzyme cannot copy an object that has both, and Wren copies the arguments of a model.

## Groups

`(trend(day) | place)` calls `read_term` with a last argument, `:place`, and names the parameters `trend_place`.
Add a method for it if each group can have a term of its own, with a row of `z` for each group, and find the row of each place in `at_rows`.
`Walk` has no such method, so users get an error that says so.

Users can ask for a parameter of its own for each group, as in `separate = (; trend_place = :σ)`.
To support it, give that method the keyword `separate`, a tuple of names, and return a vector from `parameters` for each of them.
It also makes partial pooling work, as in [Settings that differ between groups](@ref separate), where your term gets the vector worked out from a formula.
Write the keyword by its name, as `kwargs...` would accept every request without a message.

## Rows outside the term

`at_rows` runs again for every new table.
Throw an error if the term has no value for a row, as `Walk` does for a day after the last.
`known` holds the columns of `levels`, so users include days to come there.
`data` holds those of the table alone, for a term that needs to tell the two apart.
