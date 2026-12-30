# What another package adds a term with, and what the terms of this package
# are made of. A term is read once into an object of any type, a part, which
# holds names and levels. From a table the part gives its numbers, which are
# all that is needed to work out its effects.

@doc raw"""
    Parameter(size...; lower = -Inf, upper = Inf, prior = nothing)

The size and range of one parameter of a term.

`Parameter()` is one number, `Parameter(5)` a vector of 5 and
`Parameter(2, 5)` a matrix.
Everything else follows from this: the checks, the names of the parameters in
a fit, and its default prior, for which [`predictor`](@ref) has the usual ones.
Give `prior` where the range alone does not lead to a good one.

The fields are internal: `size`, `lower`, `upper` and `prior`.

# Arguments
- `size`: the size of the parameter, nothing for a single number.

# Keyword Arguments
- `lower`, `upper`: the range of the number, or of each element.
- `prior`: a distribution for the number, or for each element.
  It can also be one for the whole array, of the same size, such as a
  `Dirichlet` for numbers that add up to 1.

# Examples

```jldoctest
using ComposableFormulas: Parameter
Parameter(2, 5; lower = 0).size

# output

(2, 5)
```
"""
struct Parameter{N, D}
    "The size, `()` for a single number."
    size::Dims{N}
    "The lowest value."
    lower::Float64
    "The highest value."
    upper::Float64
    "The default prior, or `nothing` for the one its range gives."
    prior::D
end
function Parameter(
        size::Integer...; lower::Real = -Inf, upper::Real = Inf, prior = nothing
    )
    lower < upper || throw(
        ArgumentError("`lower` has to be below `upper`, got $lower and $upper")
    )
    _is_whole(prior) && Base.size(prior) != size && throw(
        DimensionMismatch(
            "the prior of a parameter of size $size is for numbers of size " *
                "$(Base.size(prior))"
        )
    )
    return Parameter(map(Int, size), Float64(lower), Float64(upper), prior)
end

# Whether a prior is one distribution for a whole array.
_is_whole(prior) = false
_is_whole(prior::Distribution) = !(prior isa UnivariateDistribution)

@doc raw"""
    read_term(model, columns, data, known)
    read_term(model, columns, data, known, group)
    read_term(model, columns, data, known, group; separate)

Read the term `model(week)` of a formula, or `(model(week) | place)`, and
return an object that describes it.

This is where another package adds a term.
Give it a method for the type of `model`, which is the object that the user
named in the formula, or two if there can be one term for each `group`.
Without the second, `(model(week) | place)` is an error.
The function gives `nothing` for an ordinary function of the columns.
What it returns can have any type, and needs methods of three more functions:

- [`parameters`](@ref): its parameters.
- [`at_rows`](@ref): its numbers for the rows of a table.
- [`row_effects`](@ref): its effect in each row.

A term with arrays also needs [`model_priors`](@ref), and [`labels`](@ref) is
optional.
Priors, known numbers, printing and fitting then work with nothing more.

# Arguments
- `model`: the object called in the formula.
- `columns`: what it is called with, a tuple of a `Symbol` for each column and
  a number for each number.
- `data`: a named tuple of the columns of the table.
- `known`: the same for `levels`, which can have rows that are not in the
  table, such as days to come.
  It is the same as `data` if `predictor` was given no `levels`.
- `group`: the name of the column after `|`.

# Keyword Arguments
- `separate`: a tuple with the names of the parameters that each group has its
  own of, from `separate` in `predictor`.
  It is given only if the user asks for it, and a method without this keyword
  is an error then.

# Examples

A term that repeats every few days, with a number for each day of the cycle:

```jldoctest
using ComposableFormulas: Parameter, predictor
using StatsModels

struct Cycle
    period::Int
end
struct CycleTerm
    period::Int
    column::Symbol
end
ComposableFormulas.read_term(c::Cycle, columns, data, known) =
    CycleTerm(c.period, only(columns))
ComposableFormulas.parameters(c::CycleTerm) = (; height = Parameter(c.period))
ComposableFormulas.at_rows(c::CycleTerm, data) = mod1.(data[c.column], c.period)
ComposableFormulas.row_effects(phase::Vector{Int}, θ) = θ.height[phase]

week = Cycle(7)
R = predictor(@formula(mu ~ 0 + week(day)), [(; day) for day in 6:9])
R((; week = (; height = [1, 2, 3, 4, 5, 6, 7])))

# output

4-element Vector{Int64}:
 6
 7
 1
 2
```
"""
read_term(model, columns, data, known) = nothing
# A call with `separate` comes here too for a model whose own method lacks it,
# as Julia looks for a method that takes the keyword.
function read_term(model, columns, data, known, group; separate = ())
    if !isempty(separate)
        part = read_term(model, columns, data, known, group)
        part === nothing && return nothing
        throw(
            ArgumentError(
                "a term of type $(typeof(model)) does not support " *
                    "`separate`, so each `$group` has the same parameters"
            )
        )
    end
    read_term(model, columns, data, known) === nothing && return nothing
    throw(
        ArgumentError(
            "a term of type $(typeof(model)) cannot have one for each `$group`"
        )
    )
end

@doc raw"""
    parameters(part)

The parameters of a term, a named tuple of [`Parameter`](@ref)s.

A fit takes them in this order.

# Arguments
- `part`: what [`read_term`](@ref) returned.

# Examples

```julia
ComposableFormulas.parameters(w::Walk) = (
    σ = Parameter(; lower = 0), z = Parameter(length(w.days)),
)
```
"""
function parameters end

@doc raw"""
    at_rows(part, data)

The numbers of a term that [`row_effects`](@ref) needs for the rows of `data`,
as an object of any type.

It is called for the table given to `predictor`, and again for any other table.
Throw an error that names the row if the term has no value there, such as a
day outside those it was built with.
Keep names and levels out of the result, as gradients run through it.

# Arguments
- `part`: what [`read_term`](@ref) returned.
- `data`: a named tuple of columns.

# Examples

```julia
ComposableFormulas.at_rows(w::Walk, data) = indexin(data[w.column], w.days)
```
"""
function at_rows end

@doc raw"""
    row_effects(numbers, θ)

The effect of a term in each row, a vector.

It is on the scale of the link, and is added to those of the other terms.
The sizes of `θ` have been checked.

# Arguments
- `numbers`: what [`at_rows`](@ref) returned.
- `θ`: the parameters, in the shape of [`parameters`](@ref).

# Examples

```julia
ComposableFormulas.row_effects(day::Vector, θ) = cumsum(θ.σ .* θ.z)[day]
```
"""
function row_effects end

@doc raw"""
    labels(part)

What `coefnames` says about a term, such as the days it covers.

The names of its parameters unless a term gives its own.

# Arguments
- `part`: what [`read_term`](@ref) returned.

# Examples

```julia
ComposableFormulas.labels(w::Walk) = w.days
```
"""
labels(part) = _labels(parameters(part))
_labels(ps::NamedTuple) = collect(keys(ps))
_labels(p::Parameter) = collect(1:prod(p.size))

@doc raw"""
    model_priors(part)

The names of the parameters of a term whose prior is part of the model, a tuple.

Such a prior says how the numbers vary, as for the steps of a random walk, and
the data alone cannot place them.
A fit without priors refuses a formula with any.
The prior of a coefficient, or of how large the steps are, is not part of the
model.

A term with only single numbers has none.
One with arrays needs a method, and returns `()` if it has none.

# Arguments
- `part`: what [`read_term`](@ref) returned.

# Examples

```julia
ComposableFormulas.model_priors(w::Walk) = (:z,)
```
"""
model_priors(part) = nothing
