@doc raw"""
The effects that a formula describes, as a function from parameters to one
number for each row of `table`, in the order of its rows.

The left side of the formula gives the link.
With `log(R)` the effects add up on the log scale and the result is above 0,
with `logit(p)` it is between 0 and 1, and with `mu` it is the sum itself.
Any function that InverseFunctions.jl can invert works, and the name inside
it is a label that need not be a column.

The right side is a sum of terms:

- `1 + age + week`, `age & week` and `age * week` are fixed effects as in
  StatsModels.jl, with one vector of parameters, `fixed`.
  There is an intercept unless the formula has `0 +`.
- `(1 | place)` is an effect for each place, `σ * z`, with the parameters
  `place = (σ, z)`.
  With a standard normal prior on `z` the places are similar to each other,
  and `σ` is how much they differ.
- `(x | place)` is a slope for the number `x` in each place, with the
  parameters `x_place = (σ, z)`.
  It adds no intercept for each place, unlike in lme4, so write
  `(1 | place) + (x | place)` for both, which are then independent.

- `rw(week)` is a random walk over the weeks, and [`ar`](@ref),
  [`arima`](@ref), [`ets`](@ref) and [`gp`](@ref) are other series.
  `rw(week, age)` has one for each age.
  They need ComposableTimeSeries.jl loaded.

A column of numbers is a number, and any other column holds groups.
The values of a group are in the order they first appear in `levels`, and a
fixed effect compares each with the first.
A column after `|` holds groups whatever its type.

Given effects `E` and another table, `effects` gives the same effects for the
rows of that table, with the same parameters.

# Arguments
- `formula`: a formula from `@formula`.
- `table`: any Tables.jl table, such as a `DataFrame` or a vector of named
  tuples.
- `E`: effects from an earlier call.

# Keyword Arguments
- `levels`: a table with every value each group can take, for when `table`
  may not have them all.
- `priors`: priors for a fit, in place of those that [`priors`](@ref) gives.
  They have the names of the parameters, as in
  `(fixed = Normal(0, 0.5), place = (; σ = Exponential(0.2)))`.
  A number in place of a distribution holds that parameter fixed.

# Examples

```jldoctest
using ComposableFormulas, StatsModels

people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
R = effects(@formula(log(R) ~ 1 + age + (1 | place)), people)
θ = (fixed = [log(1.5), log(0.5)], place = (σ = 0.1, z = [0.0, 0.0]))
round.(R(θ); digits = 2)

# output

4-element Vector{Float64}:
 1.5
 0.75
 1.5
 0.75
```

The same effects for one person:

```jldoctest
using ComposableFormulas, StatsModels

people = [(; age) for age in (:child, :adult)]
R = effects(@formula(log(R) ~ 1 + age), people)
effects(R, [(; age = :adult)])((; fixed = [0.0, log(2)]))

# output

1-element Vector{Float64}:
 2.0
```
"""
function effects(formula::FormulaTerm, table; levels = table, priors = (;))
    inverse = _inverse_link(formula.lhs)
    rhs = formula.rhs isa Tuple ? collect(Any, formula.rhs) : Any[formula.rhs]
    data = _columns(formula, table)
    known = merge(data, _columns(formula, levels; required = false))
    isgroup, isseries = map(_is_group, rhs), map(_is_series, rhs)
    fixed = _fixed(rhs[.!(isgroup .| isseries)], known)
    parts = Pair{Symbol, Reader}[]
    fixed === nothing || push!(parts, :fixed => fixed)
    for t in rhs[isgroup .| isseries]
        name, part = _is_group(t) ? _groups(t, known) : _series(t, known)
        name in first.(parts) && throw(
            ArgumentError(
                "two parts of the formula are called `$name`. Remove one, " *
                    "or rename its column"
            )
        )
        push!(parts, name => part)
    end
    isempty(parts) && throw(ArgumentError("the formula has no effects"))
    return _effects(NamedTuple(parts), inverse, formula, data, priors)
end

function effects(E::Effects, table)
    (; formula, readers, priors) = E.info
    data = _columns(formula, table)
    return _effects(readers, E.inverse, formula, data, priors)
end

# The left side: a name, or an invertible function of one.
_inverse_link(::Term) = identity
function _inverse_link(t::FunctionTerm)
    length(t.args) == 1 && only(t.args) isa Term || _throw_left()
    f = inverse(t.f)
    f isa NoInverse && throw(
        ArgumentError(
            "`$(t.f)` on the left side of the formula has no known inverse. " *
                "Use `log`, `logit`, or a function with a method of " *
                "`InverseFunctions.inverse`"
        )
    )
    return f
end
_inverse_link(t) = _throw_left()
@noinline _throw_left() = throw(
    ArgumentError(
        "the left side of the formula has to be a name, as in `mu`, or a " *
            "function of one, as in `log(R)`"
    )
)

# The columns that the right side reads, or the first one if it reads none, as
# it still gives the number of rows.
function _columns(formula, table; required = true)
    data = Tables.columntable(table)
    isempty(data) && throw(ArgumentError("the table has no columns"))
    names = _column_names(formula.rhs)
    if required
        i = findfirst(!in(keys(data)), names)
        i === nothing || throw(
            ArgumentError(
                "the table has no column `$(names[i])`. It has " *
                    _list(keys(data))
            )
        )
    end
    names = filter(in(keys(data)), names)
    required && isempty(names) && return data[(first(keys(data)),)]
    return NamedTuple{Tuple(names)}(Tuple(_column(data[k], k) for k in names))
end
_column_names(rhs) = unique(Symbol[t.sym for t in terms(rhs) if t isa Term])

function _column(x, name)
    i = findfirst(ismissing, x)
    i === nothing || throw(
        ArgumentError(
            "`$name` is missing in row $i. Fill it in, or leave the row out " *
                "of the table"
        )
    )
    # A column without missing values can still allow them in its type, and
    # one built row by row can have the type `Any`.
    return isconcretetype(eltype(x)) ? x : map(identity, x)
end

_is_group(t) = t isa FunctionTerm && t.f === (|)

# The fixed effects, or `nothing` for a formula with none.
function _fixed(plain, known)
    isempty(plain) && push!(plain, ConstantTerm(1))
    foreach(_check_interaction, plain)
    columns = _group_columns(plain)
    levels = Dict{Symbol, Vector}()
    numeric = Symbol[]
    for column in columns
        x = known[column]
        if eltype(x) <: Real
            push!(numeric, column)
        else
            levels[column] = _several(unique(x), column)
        end
    end
    # The contrasts depend on the levels alone, so the schema reads those.
    source = merge(known, NamedTuple(levels))
    hints = Dict{Symbol, Any}(
        column => DummyCoding(; levels = l) for (column, l) in levels
    )
    zero_left = FormulaTerm(ConstantTerm(0), Tuple(plain))
    term = apply_schema(
        zero_left, schema(Term.(columns), source, hints), StatisticalModel
    ).rhs
    fixed = Fixed(term, levels, numeric)
    return isempty(_names(fixed)) ? nothing : fixed
end

function _several(levels, column)
    length(levels) > 1 || throw(
        ArgumentError(
            "`$column` has fewer than two values, so there is nothing to " *
                "compare. Leave it out of the formula, or give every value " *
                "it can take in `levels`"
        )
    )
    return levels
end

# The columns that stand for themselves, rather than inside a function.
_group_columns(plain) = unique(mapreduce(_own_columns, vcat, plain))
_own_columns(t::Term) = [t.sym]
_own_columns(t::InteractionTerm) = mapreduce(_own_columns, vcat, t.terms)
_own_columns(t) = Symbol[]

# StatsModels would read `|` inside an interaction as "or", and call `rw`.
_check_interaction(t) = nothing
function _check_interaction(t::InteractionTerm)
    any(_is_group, t.terms) && throw(
        ArgumentError(
            "`(... | group)` has to be a term of its own. For a slope in " *
                "each group write `(x | group)`"
        )
    )
    i = findfirst(_is_series, t.terms)
    i === nothing || throw(
        ArgumentError(
            "`$(t.terms[i].exorig)` has to be a term of its own. For a " *
                "series in each group write the group second, as in " *
                "`rw(week, age)`"
        )
    )
    return nothing
end

function _groups(t::FunctionTerm, known)
    slope, group = t.args
    group isa Term || throw(
        ArgumentError(
            "`$(t.exorig)` needs the name of one column after `|`. To group " *
                "by two, add a column that joins them"
        )
    )
    name, x = _slope(slope, group.sym, t)
    return name => Groups(x, group.sym, unique(known[group.sym]))
end

function _slope(slope::ConstantTerm, group, t)
    slope.n == 1 || _throw_slope(group, t)
    return group, nothing
end
_slope(slope::Term, group, t) = (Symbol(slope.sym, "_", group), slope.sym)
_slope(slope, group, t) = _throw_slope(group, t)
@noinline _throw_slope(group, t) = throw(
    ArgumentError(
        "`$(t.exorig)` needs `1` or the name of one column before `|`. " *
            "Write several as separate terms, as in " *
            "`(1 | $group) + (x | $group)`"
    )
)

@doc raw"""
    logit(p)

The log odds of a share `p`, for the left side of a formula whose values lie
between 0 and 1.

It is the function of LogExpFunctions.jl.

# Examples

```jldoctest
using ComposableFormulas, StatsModels

p = effects(@formula(logit(p) ~ 1), [(; age = :child)])
p((; fixed = [logit(0.25)]))

# output

1-element Vector{Float64}:
 0.25
```
"""
logit
