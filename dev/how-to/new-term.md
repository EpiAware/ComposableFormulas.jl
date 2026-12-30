# Add a term from your own package

This page is for package authors who want their model to work inside a formula, as in `trend(week)`. You need a Julia type for the model. To use terms that exist already, see [Effects of groups](/tutorials/groups#groups).

```julia
using Pkg
Pkg.add("ComposableFormulas")
```

The code on this page also uses StatsModels and InferenceAdapters.

## The whole of a term

Here a random walk becomes a term. The user makes the model beside the formula, and calls it on a column.

```julia
using ComposableFormulas: ComposableFormulas, Parameter, predictor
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
ComposableFormulas.model_priors(::WalkTerm) = (:z,)
```

A formula can now hold it.

```julia
trend = Walk()
R = predictor(@formula(log(R) ~ 1 + trend(day)), [(; day) for day in 1:5])
R((intercept = 0.0, trend = (σ = 0.1, z = [0, 1, 1, -1, 2])))
```

```ansi
5-element Vector{Float64}:
 1.0
 1.1051709180756477
 1.2214027581601699
 1.1051709180756477
 1.3498588075760032
```

The name `trend` is the one the user chose, and labels the parameters.

## What each function does

| Function                                                      | Gives                                                                  |
|:------------------------------------------------------------- |:---------------------------------------------------------------------- |
| [`read_term`](/lib/public#ComposableFormulas.read_term)       | Your own object, with the names, steps and groups that the term covers |
| [`parameters`](/lib/public#ComposableFormulas.parameters)     | The size and range of each parameter                                   |
| [`at_rows`](/lib/public#ComposableFormulas.at_rows)           | What the values need for the rows of a table                           |
| [`row_effects`](/lib/public#ComposableFormulas.row_effects)   | The effect in each row                                                 |
| [`labels`](/lib/public#ComposableFormulas.labels)             | What `coefnames` says, if the names of the parameters are not enough   |
| [`model_priors`](/lib/public#ComposableFormulas.model_priors) | Which parameters have a prior that is part of the model                |

The checks on sizes, the priors, the known numbers and the fit all come from `parameters`.

```julia
using InferenceAdapters: priors
priors(R)
```

```ansi
intercept ~ Normal(0.0, 1.0)    # default
trend.σ ~ truncated(Normal(0.0, 0.5), 0.0, nothing)    # default
```

`σ` has half of a normal distribution, as it cannot go below 0. Give `Parameter` a `prior` where the range does not lead to a good one. It can be one distribution for a whole array, such as a `Dirichlet` for shares that add up to 1.

The prior of `z` is part of the model, as it says that the steps are similar in size, so it is not listed and a user cannot change it. With `model_priors` a maximum likelihood fit, which has no priors, refuses the term with a clear error. A term with arrays and no such method is refused too, so return `()` if none of its priors are part of the model.

## What `at_rows` returns

Hold numbers in arrays, and not as single `Float64` fields. Enzyme cannot copy an object that has both, and Wren copies the arguments of a model.

In `row_effects`, fill an array of a known size, and do not grow one with `push!`. Enzyme can lose part of the gradient of a vector that grows, without an error.

## Groups

`(trend(day) | place)` calls `read_term` with a last argument, `:place`, and names the parameters `trend_place`. Add a method for it if each group can have a term of its own, with a row of `z` for each group, and find the row of each place in `at_rows`. `Walk` has no such method, so users get an error that says so.

Users can ask for a parameter of its own for each group, as in `separate = (; trend_place = :σ)`. To support it, give that method the keyword `separate`, a tuple of names, and return a vector from `parameters` for each of them. It also makes partial pooling work, as in [Settings that differ between groups](/tutorials/separate#separate), where your term gets the vector worked out from a formula. Write the keyword by its name, as `kwargs...` would accept every request without a message.

## Rows outside the term

`at_rows` runs again for every new table. Throw an error if the term has no value for a row, as `Walk` does for a day after the last. `known` holds the columns of `levels`, so users include days to come there. `data` holds those of the table alone, for a term that needs to tell the two apart.
