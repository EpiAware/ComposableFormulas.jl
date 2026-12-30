# Public API — ComposableFormulas.jl

Write a formula over a table to make any number in a model depend on age, place
and other groups.

# Examples

```jldoctest
using ComposableFormulas: predictor
using StatsModels

people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)

# output

predictor(@formula(log(R) ~ 1 + age + (1 | place)), 4 rows)
```

## `Parameter`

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

## `Predictor`

What [`predictor`](@ref) builds from a formula and a table: a function from
parameters to one number for each row.

Call it as `R(θ)`, where `θ` is a named tuple with an entry for each part of
the formula:

- `intercept`, one number, unless the formula has `0 +`.
- `coef`, a vector with a number for each other coefficient, if it has any.
- `place = (σ, z)` for a group `(1 | place)`, where `σ` is how much places
  differ and `z` has a number for each place.
  With `centred = :place` it is `place = (σ, level)`, where `level` is the
  intercept of each place.
- the name that the user gave a term of another package, with its parameters.

`coefnames(R)` says what each number in `coef` and `z` is.

The fields are internal: `parts`, `offset`, `inverse`, `parameters`, `held`,
`arrangement` and `info`.

# Examples

```jldoctest
using ComposableFormulas: predictor
using StatsModels

R = predictor(@formula(log(R) ~ 1 + age), [(; age = :child), (; age = :adult)])
R((intercept = 0.0, coef = [log(2)]))

# output

2-element Vector{Float64}:
 1.0
 2.0
```

## `at_rows`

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

## `labels`

    labels(part)

What `coefnames` says about a term, such as the days it covers.

The names of its parameters unless a term gives its own.

# Arguments
- `part`: what [`read_term`](@ref) returned.

# Examples

```julia
ComposableFormulas.labels(w::Walk) = w.days
```

## `logit`

    logit(p)

The log odds of a share `p`, for the left side of a formula whose values lie
between 0 and 1, from LogExpFunctions.jl.

# Examples

```jldoctest
using ComposableFormulas: predictor, logit
using StatsModels

p = predictor(@formula(logit(p) ~ 1), [(; age = :child)])
p((; intercept = logit(0.25)))

# output

1-element Vector{Float64}:
 0.25
```

## `model_priors`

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

## `offset`

    offset(x)

A known number for each row, added on the scale of the link, for the right side
of a formula.

It is usually the log of a population or of the time at risk, so that the other
effects are on the rate.
It has no parameter.
The function is that of StatsAPI.jl, which other packages use too.

# Examples

```jldoctest
using ComposableFormulas: predictor, offset
using StatsModels

table = [(; population = 1000), (; population = 5000)]
cases = predictor(@formula(log(cases) ~ 1 + offset(log(population))), table)
round.(cases((; intercept = log(0.01))); digits = 2)

# output

2-element Vector{Float64}:
 10.0
 50.0
```

## `parameters`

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

## `predictor`

The predictor that a formula describes, a function from parameters to one
number for each row of `table`, in the order of its rows.

The left side of the formula gives the link.
With `log(R)` the effects add up on the log scale and the result is above 0,
with `logit(p)` it is between 0 and 1, and with `mu` it is the sum itself.
Any function that InverseFunctions.jl can invert works, and the name inside
it is a label that need not be a column.

The right side is a sum of terms:

- `1 + age + week`, `age & week` and `age * week` are as in StatsModels.jl,
  with the number `intercept` and the vector `coef` as parameters.
  There is no `intercept` if the formula has `0 +`, and no `coef` if it has
  nothing else.
  A function, as in `log(week)`, gets one row at a time.
- `(1 | place)` is an effect for each place, `σ * z`, with the parameters
  `place = (σ, z)`.
  With a standard normal prior on `z` the places are similar to each other,
  and `σ` is how much they differ.
- `offset(log(population))` adds a known number to each row, with nothing to
  estimate, where `log(population)` alone has a slope.
  Write `using ComposableFormulas: offset`.
- `(x | place)` is a slope for the number `x` in each place, with the
  parameters `x_place = (σ, z)`.
  It adds no intercept for each place, unlike in lme4, so write
  `(1 | place) + (x | place)` for both, which are then independent.
- `(1 | day & place)` has a number for each combination of a day and a place in
  the table, with the parameters `day_place = (σ, z)`.

A column of numbers is a number, and any other column holds groups.
The values of a group are in the order they first appear in `levels`, and a
coefficient compares each with the first.
A column after `|` holds groups whatever its type.

Every parameter has a prior for a fit, which `priors(E)` lists, and
`@uncertain` gives a copy with others, or with numbers that are known.
Both are from InferenceAdapters.jl.
They use the names of the formula, as in `age["old"]` for one coefficient and
`place.σ` for a group.
The priors are on the scale of the link, and unless you change them:

- `Normal(0, 1)` for a number that can take any value: the intercept, each
  coefficient, and each `z`, which makes groups similar to each other.
- half of a `Normal(0, 0.5)` for a number above 0, such as `σ`, how much groups
  differ.
- `Uniform` for a number between two others.
- the one that a term of another package gives, if it has its own.

The `z` and `level` of a group are part of the model, so their priors are not
listed and cannot be changed.
With Enzyme, a function that holds a predictor in a local variable needs
`AutoEnzyme(; function_annotation = Enzyme.Const)`, as one that holds any
other array does.
In forward mode a global variable passed among the parameters gives an error
unless it is `const`.
If only one number is estimated, Enzyme can instead give a wrong gradient for a
global `σ`, without an error.

Given a predictor `E` and another table, `predictor` gives the same one for the
rows of that table, with the same parameters.
A single row, as in `predictor(E, (; age = :adult))`, gives one number and not a
vector.

Build a predictor outside the function whose gradient a fit takes, and pass
only its parameters in.
ForwardDiff and Enzyme both stop with an error if the formula is built inside,
for instance to put estimated values in a column of the table.

# Arguments
- `formula`: a formula from `@formula`.
- `table`: any Tables.jl table, such as a `DataFrame` or a vector of named
  tuples.
- `E`: a predictor from an earlier call.

# Keyword Arguments
- `levels`: a table with every value each group can take, for when `table`
  may not have them all.
- `by`: columns to arrange the numbers by, as in `by = (:place, :day)`, which
  gives a matrix with a row for each place and a column for each day.
  Numbers and dates go from first to last, and groups are in the order they
  appear in the table.
  The table can be in any order, and needs one row for each place and day.
  A day that is in no row has no column.
  A table with a row for each group can stand for several columns, as in
  `by = (groups, :day)` with `groups = [(age = :child, place = :north), ...]`.
  The matrix then has a row for each group, in the order of `groups`.
- `centred`: the name of one group, as in `centred = :place` for `(1 | place)`.
  Its parameters are then `place = (σ, level)`, where `level` is the intercept
  of each place, on the scale of the link, with the prior
  `Normal(intercept, σ)`.
  The model is the same, and a fit is much faster if each place has many
  records.
  With few records it can be slower.
  To centre some places and not others, give their names, as in
  `centred = (; place = ["north", "south"])`, or a condition on the number of
  rows of a place in the table, as in `centred = (; place = >=(50))` for 50 or
  more.
  A row that counts many records is still one row.
  This helps if a few places have many records and most have almost none.
  The parameters are `place = (σ, level)` whichever places are centred.
  Only the names in the chain itself differ, with `place.level` for the places
  that are and `place.z` for the others.
- `qr`: with `true`, a fit works on uncorrelated numbers in place of the
  coefficients of the covariates.
  It is much faster if the covariates are correlated or far from 0.
  The model is the same, with the priors on the coefficients as they were
  written, which cannot have limits.
  Only columns of numbers among the coefficients change, and the parameters
  are the usual ones.
  In the chain itself `coef_rotated` takes the place of `intercept` and
  `coef`, and `place.level_rotated` that of the `place.level` of a `centred`
  group.
- `separate`: parameters that differ between groups, for a model of another
  package that supports it.
  With `(trend(week) | place)`, `separate = (; trend_place = :σ)` gives each
  place its own `σ`, and a tuple of names does so for several parameters.
  A formula in place of the name lets places inform each other, as in
  `separate = (; trend_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))))`.
  It can have any term that a formula can, and reads one row for each place, so
  its columns need one value for each place.
  The parameters and priors of `σ` are then those of its formula.
  For `(1 | place)` itself, `(; place = (; σ = @formula(log(σ) ~ 0 + region)))`
  gives the places of each region a `σ`.

# Examples

```jldoctest
using ComposableFormulas: predictor
using StatsModels

people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)
θ = (
    intercept = log(1.5), coef = [log(0.5)],
    place = (σ = 0.1, z = [0.0, 0.0]),
)
round.(R(θ); digits = 2)

# output

4-element Vector{Float64}:
 1.5
 0.75
 1.5
 0.75
```

With `by`, the numbers form an array:

```jldoctest
using ComposableFormulas: predictor
using StatsModels

table = [(; place, day) for place in (:north, :south) for day in 1:3]
R = predictor(@formula(mu ~ 0 + place + day), table; by = (:place, :day))
R((; coef = [10, 20, 1]))

# output

2×3 Matrix{Float64}:
 11.0  12.0  13.0
 21.0  22.0  23.0
```

With another prior and a known number:

```jldoctest
using ComposableFormulas: predictor
using Distributions, StatsModels
using InferenceAdapters: @uncertain, priors

people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)
priors(
    @uncertain R begin
        age[:adult] ~ Normal(0, 0.5)
        place.σ = 0.2
    end
)

# output

intercept ~ Normal(0.0, 1.0)    # default
age[:adult] ~ Normal(0.0, 0.5)
place.σ = 0.2
```

The same predictor for one person:

```jldoctest
using ComposableFormulas: predictor
using StatsModels

people = [(; age) for age in (:child, :adult)]
R = predictor(@formula(log(R) ~ 1 + age), people)
predictor(R, (; age = :adult))((intercept = 0.0, coef = [log(2)]))

# output

2.0
```

## `read_term`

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

## `row_effects`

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
