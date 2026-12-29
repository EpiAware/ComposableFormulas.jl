@doc raw"""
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
"""
function predictor(
        formula::FormulaTerm, table; levels = table, by = nothing,
        centred = nothing, separate = (;), qr = false
    )
    inverse = _inverse_link(formula.lhs)
    rhs = formula.rhs isa Tuple ? collect(Any, formula.rhs) : Any[formula.rhs]
    data = _columns(formula, _is_row(table) ? [table] : table)
    by = _sides(by)
    known = levels === table ? data :
        merge(data, _columns(formula, levels; required = false))
    filter!(!_is_offset, rhs)
    apart = _separate(separate)
    own = map(t -> _own_term(t, data, known, apart), rhs)
    coef = _coefficients(rhs[own .=== nothing], known)
    parts = Pair{Symbol, Any}[]
    coef === nothing || push!(parts, :coef => coef)
    for (name, part) in filter(!isnothing, own)
        _check_name(name)
        name in first.(parts) && throw(
            ArgumentError(
                "two parts of the formula are called `$name`. Remove one, " *
                    "or rename its column"
            )
        )
        push!(parts, name => part)
    end
    isempty(parts) && throw(ArgumentError("the formula has no effects"))
    _check_separate(apart, first.(parts))
    groups = Dict(
        first(part) => _grouping(t) for (t, part) in zip(rhs, own)
            if _is_group(t)
    )
    terms = _pool(NamedTuple(parts), apart, groups, table, levels)
    terms = _centre(terms, centred, data)
    _asks_for(qr) && (terms = _rotate(terms, (;), data))
    return _predictor(
        terms, inverse, formula, table, (;), by, centred, separate, qr
    )
end

function predictor(E::Predictor, table)
    (; formula, terms, priors, by, centred, separate, qr) = E.info
    return _predictor(
        terms, E.inverse, formula, table, priors, by, centred, separate, qr
    )
end
_asks_for(qr::Bool) = qr
_asks_for(qr) = throw(ArgumentError("`qr` is `true` or `false`"))

# The parameters to give each group its own of, as a tuple for each term, or as
# a named tuple with their formulas.
_separate(separate::NamedTuple) = map(_names, separate)
_separate(separate) = _throw_separate()
_names(name::Symbol) = (name,)
_names(names::Tuple{Symbol, Vararg{Symbol}}) = names
_names(formulas::NamedTuple) =
    !isempty(formulas) && all(f -> f isa FormulaTerm, formulas) ? formulas :
    _throw_separate()
_names(names) = _throw_separate()
_throw_separate() = throw(
    ArgumentError(
        "`separate` has the name of a term and its parameters, as in " *
            "`separate = (; trend_place = :σ)`, or `(:σ, :ρ)` for several. " *
            "For groups that inform each other write a formula, as in " *
            "`(; σ = @formula(log(σ) ~ 1 + (1 | place)))`"
    )
)
function _check_separate(separate, names)
    i = findfirst(!in(names), collect(keys(separate)))
    i === nothing || throw(
        ArgumentError(
            "`separate` names the term `$(keys(separate)[i])`, and the " *
                "formula has " * _list(names)
        )
    )
    for name in keys(separate)
        name === :coef && _throw_inseparable(name)
    end
    return nothing
end
_throw_inseparable(name) = throw(
    ArgumentError(
        "the term `$name` cannot have a parameter for each group. `separate` " *
            "is for a model of another package, as in " *
            "`(trend(week) | place)`, or for the `σ` of `(1 | place)` by " *
            "another column, as in `(; σ = @formula(log(σ) ~ 0 + region))`"
    )
)

# The parts with one group centred on the intercept.
_centre(parts, ::Nothing, data) = parts
_centre(parts, group::Symbol, data) = _centre(parts, group, data, nothing)
_centre(parts, centred::NamedTuple{K}, data) where {K} = length(K) == 1 ?
    _centre(parts, only(K), data, only(centred)) : _throw_centred()
_centre(parts, centred, data) = _throw_centred()
function _centre(parts, group, data, rule)
    part = get(parts, group, nothing)
    part isa Pooled && throw(
        ArgumentError("`$group` cannot be in both `centred` and `separate`")
    )
    part isa Groups && part.slope === nothing || throw(
        ArgumentError(
            "`centred = :$group` needs the term `(1 | $group)` in the " *
                "formula. A slope, as in `(x | $group)`, cannot be centred"
        )
    )
    coef = get(parts, :coef, nothing)
    coef !== nothing && first(coef.term.terms) isa InterceptTerm{true} ||
        throw(
        ArgumentError(
            "`centred = :$group` needs an intercept in the formula, as in " *
                "`1 + (1 | $group)`"
        )
    )
    which = _which(rule, part.levels, data[part.group], group)
    (; term, levels, numeric) = coef
    return merge(
        parts, (; coef = Coefficients(term, levels, numeric, true, nothing)),
        NamedTuple{(group,)}((Centred(part, which),))
    )
end
_throw_centred() = throw(
    ArgumentError(
        "`centred` is the name of one group, as in `centred = :place`, or " *
            "says which of its values to centre, as in " *
            "`(; place = [\"north\"])` or `(; place = >=(50))`. " *
            "The formula has one intercept, so only one group can have it"
    )
)

# Which levels to centre: all of them, those in a list, or those whose number
# of rows in the table meets a condition.
_which(::Nothing, levels, x, group) = fill(true, length(levels))
const _Names = Union{AbstractVector, Tuple, AbstractSet}
function _which(names::_Names, levels, x, group)
    i = findfirst(!in(levels), collect(names))
    i === nothing || throw(
        ArgumentError(
            "`centred` names `$(collect(names)[i])`, which is not a value of " *
                "`$group`. It has " * _list(levels)
        )
    )
    return Bool[level in names for level in levels]
end
_which(rule::Function, levels, x, group) =
    Bool[rule(count(isequal(level), x)) for level in levels]
_which(rule, levels, x, group) = _throw_centred()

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
    return _with_right_gradient(f)
end
_inverse_link(t) = _throw_left()
# In Reactant.jl 0.2.328 the gradient of `atanh` has the wrong sign, without an
# error, and `acoth` calls it. These are the inverses of `tanh` and `coth`. Its
# numbers are not `Real`, so for any other they are the functions of Julia.
_with_right_gradient(f) = f
_with_right_gradient(::typeof(atanh)) = _atanh
_with_right_gradient(::typeof(acoth)) = _acoth
_atanh(x::Real) = atanh(x)
_atanh(x) = (log1p(x) - log1p(-x)) / 2
_acoth(x::Real) = acoth(x)
_acoth(x) = _atanh(inv(x))
@noinline _throw_left() = throw(
    ArgumentError(
        "the left side of the formula has to be a name, as in `mu`, or a " *
            "function of one, as in `log(R)`"
    )
)

# The columns that the right side reads, or the first one if it reads none, as
# it still gives the number of rows.
function _columns(formula, table; required = true, by = nothing)
    data = Tables.columntable(table)
    isempty(data) && throw(ArgumentError("the table has no columns"))
    names = _column_names(formula.rhs)
    names = union(names, _by_columns(by))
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
    data = NamedTuple{Tuple(names)}(Tuple(_column(data[k], k) for k in names))
    return foldl(_joined, _groupings(formula.rhs); init = data)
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

# The sum of the offsets in each row, or `nothing` for a formula with none.
_is_offset(t) = t isa FunctionTerm && t.f === offset
function _offsets(formula, data)
    rhs = formula.rhs isa Tuple ? formula.rhs : (formula.rhs,)
    each = [_offset(t, data) for t in rhs if _is_offset(t)]
    return isempty(each) ? nothing : reduce(+, each)
end
function _offset(t, data)
    length(t.args) == 1 || throw(
        ArgumentError("`$(t.exorig)` needs one column, or one function of it")
    )
    _check_by_row(t)
    n = length(first(data))
    x = n == 0 ? Float64[] : _numbers(only(t.args), data, n)
    eltype(x) <: Real || throw(
        ArgumentError("`$(t.exorig)` gives values that are not numbers")
    )
    i = findfirst(!isfinite, x)
    i === nothing || throw(
        DomainError(x[i], "`$(t.exorig)` is not finite in row $i")
    )
    return Vector{Float64}(x)
end
_numbers(t::ConstantTerm, data, n) = fill(t.n, n)
_numbers(t::Term, data, n) = data[t.sym]
_numbers(t, data, n) = vec(modelcols(t, data))

_is_group(t) = t isa FunctionTerm && t.f === (|)

# What is after `|`: one column, or several joined by `&`. Those become one
# column, with a level for each combination that a table has.
struct Grouping
    columns::Vector{Symbol}
end
_column_name(g::Grouping) = Symbol(join(g.columns, " & "))
_part_name(g::Grouping) = Symbol(join(g.columns, "_"))

_groupings(rhs) = [
    _grouping(t) for t in (rhs isa Tuple ? rhs : (rhs,)) if _is_group(t)
]
function _grouping(t)
    columns = _joined_columns(last(t.args))
    columns === nothing && throw(
        ArgumentError(
            "`$(t.exorig)` needs the name of a column after `|`, or several " *
                "joined by `&`, as in `(1 | day & place)`"
        )
    )
    return Grouping(columns)
end
_joined_columns(t) = nothing
_joined_columns(t::Term) = [t.sym]
function _joined_columns(t::FunctionTerm)
    t.f === (&) || return nothing
    each = map(_joined_columns, t.args)
    return any(isnothing, each) ? nothing : reduce(vcat, each)
end

# The levels have the names that StatsModels gives an interaction.
function _joined(data, (; columns)::Grouping)
    length(columns) > 1 && all(in(keys(data)), columns) || return data
    x = map(eachindex(data[first(columns)])) do i
        join(("$k: $(data[k][i])" for k in columns), " & ")
    end
    name = _column_name(Grouping(columns))
    return merge(data, NamedTuple{(name,)}((x,)))
end

# The name and the part of a term with parameters of its own, or `nothing` for
# one that belongs to the coefficients.
_own_term(t, data, known, separate) = nothing
_own_term(t::FunctionTerm, data, known, separate) = _is_group(t) ?
    _groups(t, data, known, separate) :
    _model_term(t, data, known, nothing, separate)

function _model_term(t::FunctionTerm, data, known, group, separate)
    columns = Tuple(map(_argument, t.args))
    model = Symbol(first(t.exorig.args))
    name = group === nothing ? model : Symbol(model, "_", _part_name(group))
    part = group === nothing ? read_term(t.f, columns, data, known) :
        _group_term(
            t, columns, data, known, _column_name(group),
            get(separate, name, ())
        )
    part === nothing && return nothing
    group === nothing && haskey(separate, name) && throw(
        ArgumentError(
            "`$(t.exorig)` has no groups, so `separate` cannot give each one " *
                "its own parameter. Write `($(t.exorig) | group)`"
        )
    )
    return name => part
end
_group_term(t, columns, data, known, group, ::Tuple{}) =
    read_term(t.f, columns, data, known, group)
_group_term(t, columns, data, known, group, separate) =
    read_term(t.f, columns, data, known, group; separate)
_group_term(t, columns, data, known, group, separate::NamedTuple) =
    _group_term(t, columns, data, known, group, keys(separate))
_argument(t::Term) = t.sym
_argument(t::ConstantTerm) = t.n
_argument(t) = t

# `coef ~ prior` could otherwise mean the column or every coefficient.
_check_name(name) = name in (:intercept, :coef) && throw(
    ArgumentError(
        "a term cannot be called `$name`, which is the name of a parameter. " *
            "Rename it"
    )
)

# The intercept and slopes, or `nothing` for a formula with neither.
function _coefficients(plain, known)
    isempty(plain) && push!(plain, ConstantTerm(1))
    foreach(t -> t isa Term && _check_name(t.sym), plain)
    foreach(_check_interaction, plain)
    foreach(t -> _check_arithmetic(t, known), plain)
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
    coef = Coefficients(term, levels, numeric)
    return isempty(labels(coef)) ? nothing : coef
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

# StatsModels would read `|` inside an interaction as "or", and call a model.
_check_interaction(t) = nothing
function _check_interaction(t::InteractionTerm)
    any(_is_group, t.terms) && throw(
        ArgumentError(
            "`(... | group)` has to be a term of its own. For a slope in " *
                "each group write `(x | group)`"
        )
    )
    any(_is_offset, t.terms) && throw(
        ArgumentError(
            "`offset(...)` has to be a term of its own, as in " *
                "`1 + age + offset(log(population))`"
        )
    )
    i = findfirst(x -> _is_model(x), t.terms)
    i === nothing || throw(
        ArgumentError(
            "`$(t.terms[i].exorig)` has to be a term of its own. For one in " *
                "each group write `($(t.terms[i].exorig) | group)`"
        )
    )
    return nothing
end
# These change the terms of a formula in R and brms, and are arithmetic on the
# columns here.
_check_arithmetic(t, known) = nothing
_check_arithmetic(t::InteractionTerm, known) =
    foreach(x -> _check_arithmetic(x, known), t.terms)
function _check_arithmetic(t::FunctionTerm, known)
    _check_by_row(t)
    t.f === (:) && throw(
        ArgumentError(
            "`$(t.exorig)` is not an interaction. Write one as `age & place`"
        )
    )
    t.f === (/) && any(x -> _is_text(x, known), t.args) && throw(
        ArgumentError(
            "`$(t.exorig)` divides, and needs columns of numbers. For the " *
                "effect of `place` in each `age` write `age + age & place`"
        )
    )
    first_is_sum = _is_sum(first(t.args))
    if t.f === (-) && length(t.args) == 2 &&
            (first_is_sum || _is_one(last(t.args)))
        throw(
            ArgumentError(
                "`$(t.exorig)` does not take a term out of the formula. For " *
                    "no intercept start with `0 +`, and leave out any other " *
                    "term. To subtract from a column write `(week - 5)` in " *
                    "brackets, or add the result to the table"
            )
        )
    end
    t.f === (^) && first_is_sum && throw(
        ArgumentError(
            "`$(t.exorig)` does not give interactions. Write them as " *
                "`x * week`, or add the power to the table as a column"
        )
    )
    return nothing
end
_is_sum(t) = t isa FunctionTerm && t.f in (+, -) && length(t.args) > 1
_is_text(t, known) = t isa Term && !(eltype(known[t.sym]) <: Real)
_is_one(t) = t isa ConstantTerm && t.n == 1

# A function in a formula gets one row at a time, so the mean of a column would
# be the column itself.
const _WHOLE_COLUMN = (
    mean, median, std, var, sum, prod, maximum, minimum, extrema, cumsum,
    cumprod, length,
)
_check_by_row(t) = nothing
function _check_by_row(t::FunctionTerm)
    any(f -> f === t.f, _WHOLE_COLUMN) && throw(
        ArgumentError(
            "`$(t.exorig)` in a formula works on one row at a time, and not " *
                "on the whole column. Add the result to the table as a column"
        )
    )
    return foreach(_check_by_row, t.args)
end

# Whether another package has a method for the function in a term.
_is_model(t) = false
_is_model(t::FunctionTerm) =
    which(read_term, Tuple{typeof(t.f), Tuple, NamedTuple, NamedTuple}) !==
    which(read_term, Tuple{Any, Any, Any, Any})

function _groups(t::FunctionTerm, data, known, separate)
    slope, group = first(t.args), _grouping(t)
    column = _column_name(group)
    if slope isa FunctionTerm
        term = _model_term(slope, data, known, group, separate)
        return term === nothing ? _throw_slope(column, t) : term
    end
    name, x = _slope(slope, _part_name(group), column, t)
    levels = unique(known[column])
    haskey(separate, name) || return name => Groups(x, column, levels, false)
    _check_spread(separate[name], name, column)
    return name => Groups(x, column, levels, true)
end

# One effect for each place cannot tell a `σ` for each place, but it can tell
# one for places that share a value of another column.
_check_spread(separate, name, group) = _throw_inseparable(name)
function _check_spread(formulas::NamedTuple{(:σ,)}, name, group)
    rhs = formulas.σ.rhs
    for t in (rhs isa Tuple ? rhs : (rhs,))
        by = _is_group(t) ? _grouping(t) : Grouping(_own_columns(t))
        _column_name(by) === group || continue
        throw(
            ArgumentError(
                "the formula of `$name.σ` has an effect for each `$group`, " *
                    "which has one value of `$name` each. Use a column that " *
                    "several share, as in `log(σ) ~ 0 + region`"
            )
        )
    end
    return nothing
end

function _slope(slope::ConstantTerm, name, column, t)
    slope.n == 1 || _throw_slope(column, t)
    return name, nothing
end
_slope(slope::Term, name, column, t) =
    (Symbol(slope.sym, "_", name), slope.sym)
_slope(slope, name, column, t) = _throw_slope(column, t)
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
"""
logit(p)

@doc raw"""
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
"""
offset(x)
