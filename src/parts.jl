# The terms of this package: coefficients, and groups that are similar to each
# other. Both use the functions of `terms.jl`, as those of other packages do.

# The terms that StatsModels makes of them are not kept, as a predictor would
# then carry them into every gradient, where nothing reads them and Reactant.jl
# cannot follow their types. `_processed` makes them again for a new table and
# for the names in `priors`.
struct Coefficients
    "The terms as they are written in the formula."
    written::Vector{Any}
    "For each column of groups, its levels and how StatsModels codes them. It
    follows from the levels alone, so other levels need a new one, made from
    them, and not an edit of this."
    coding::Dict{Symbol, Any}
    numeric::Vector{Symbol}
    names::Vector{String}
    "The groups that each is compared with, as text, or \"\"."
    compared::Vector{String}
    "Whether the levels of a centred group hold the intercept."
    centred::Bool
    "For `qr`, a `Rotation` of the covariates."
    rotation::Any
end
# Also gives the terms, for the table that they are first used with.
function Coefficients(written, levels, numeric)
    # The only place that makes the coding, from the levels and nothing else.
    coding = Dict{Symbol, Any}(
        name =>
            concrete_term(Term(name), l, DummyCoding(; levels = l)).contrasts
            for (name, l) in levels
    )
    processed = _processed(written, coding, numeric)
    names = vcat(String[], coefnames(MatrixTerm(processed)))
    compared = mapreduce(_compared, vcat, processed; init = String[])
    return Coefficients(
            written, coding, numeric, names, compared, false, nothing
        ), processed
end
_with(p::Coefficients; centred = p.centred, rotation = p.rotation) =
    Coefficients(
    p.written, p.coding, p.numeric, p.names, p.compared, centred, rotation
)

_processed(p::Coefficients) = _processed(p.written, p.coding, p.numeric)
function _processed(written, coding, numeric)
    # The schema has a term for each column. A number needs no summary here.
    known = Dict{Symbol, Any}(
        name => CategoricalTerm(name, c) for (name, c) in coding
    )
    for name in numeric
        known[name] = ContinuousTerm(name, 0.0, 0.0, 0.0, 0.0)
    end
    names = Tuple(keys(known))
    # It asks for a table, and reads nothing from it, as `known` has the terms.
    unread = NamedTuple{names}(map(_ -> [0.0], names))
    zero_left = FormulaTerm(ConstantTerm(0), Tuple(written))
    return apply_schema(
        zero_left, schema(Term[Term(name) for name in names], unread, known),
        StatisticalModel
    ).rhs.terms
end

# The columns of a few numbers form a matrix `X`. A term with many groups would
# fill it with zeros, so it keeps the column that each row is in.
struct CoefficientNumbers{I <: Tuple}
    X::Matrix{Float64}
    "The column of `X` in the parameters."
    columns::Vector{Int}
    "The terms kept as an index."
    indexed::I
end

# A formula with an intercept and no other coefficient, which is one number
# for every row. Beside other columns, a column of ones in `X` is faster.
struct InterceptAlone end
# The same if the levels of a centred group hold the intercept.
struct InterceptInLevels end

struct Indexed{W <: Union{Nothing, Vector{Float64}}}
    "The parameter of each row, plus one, and 1 for a row with none."
    at::Vector{Int}
    weight::W
end

struct Groups
    slope::Union{Nothing, Symbol}
    group::Symbol
    levels::Vector
    "Whether each group has its own `σ`, which then has a formula."
    separate::Bool
end

# Groups whose parameters are their own intercepts, `level`, drawn around the
# intercept of the formula.
struct Centred
    groups::Groups
    "Whether a fit works on the level of each group, or on its `z`."
    which::Vector{Bool}
end

struct CentredNumbers
    level::Vector{Int}
end

struct GroupNumbers{W <: Union{Nothing, Vector{Float64}}}
    level::Vector{Int}
    weight::W
end

at_rows(p::Coefficients, data) = _at_rows(p, data, nothing)
# With the terms that StatsModels made, if they are at hand.
_at_rows(part, data, processed) = at_rows(part, data)
function _at_rows(p::Coefficients, data, processed)
    names, last = labels(p), 0
    names == ["(Intercept)"] &&
        return p.centred ? InterceptInLevels() : InterceptAlone()
    for (column, coding) in p.coding
        _level(coding.levels, data[column], column)
    end
    foreach(column -> _check_numeric(data[column], column), p.numeric)
    small, columns, indexed = Any[], Int[], Any[]
    for t in (processed === nothing ? _processed(p) : processed)
        here = (last + 1):(last + width(t))
        last += width(t)
        if _has_many_groups(t)
            push!(indexed, _index(t, data, first(here) - 1))
        else
            push!(small, t)
            append!(columns, here)
        end
    end
    X = _matrix(small, names[columns], data)
    # The intercept is the first column.
    p.centred && fill!(view(X, :, 1), 0)
    return CoefficientNumbers(X, columns, Tuple(indexed))
end

# A matrix has the faster gradients for a few columns.
_has_many_groups(t) = width(t) > 16 && _is_indexable(t)
_is_indexable(::CategoricalTerm) = true
_is_indexable(t::InteractionTerm) =
    all(x -> x isa CategoricalTerm || width(x) == 1, t.terms)
_is_indexable(t) = false

function _index(t, data, before)
    parts = t isa InteractionTerm ? t.terms : (t,)
    at, step = ones(Int, length(first(data))), 1
    weight = nothing
    for part in parts
        if part isa CategoricalTerm
            column = _column_of_level(part)
            level = data[part.sym]
            for (i, l) in enumerate(level)
                c = column[l]
                at[i] = c == 0 || at[i] == 0 ? 0 : at[i] + (c - 1) * step
            end
            step *= width(part)
        else
            x = vec(_matrix([part], [string(part)], data))
            weight = weight === nothing ? x : weight .* x
        end
    end
    return Indexed([a == 0 ? 1 : before + a + 1 for a in at], weight)
end
# Dummy coding gives a level one column, or none if the others are compared
# with it.
_column_of_level(t::CategoricalTerm) = Dict(
    level => something(findfirst(!iszero, t.contrasts.matrix[i, :]), 0)
        for (i, level) in enumerate(t.contrasts.levels)
)

function _matrix(terms, names, data)
    n = length(first(data))
    # StatsModels gives no columns when there are no rows.
    (n == 0 || isempty(names)) && return zeros(n, length(names))
    X = modelcols(MatrixTerm(Tuple(terms)), data)
    eltype(X) <: Real || throw(
        ArgumentError(
            "a function in the formula gives values that are not numbers. " *
                "Add them to the table as a column, which can hold groups"
        )
    )
    for j in axes(X, 2), i in axes(X, 1)
        isfinite(X[i, j]) || throw(
            DomainError(X[i, j], "`$(names[j])` is not finite in row $i")
        )
    end
    return Matrix{Float64}(X)
end

function at_rows(p::Groups, data)
    level = _level(p.levels, data[p.group], p.group)
    return GroupNumbers(level, _weight(p.slope, data))
end

function at_rows(p::Centred, data)
    (; levels, group) = p.groups
    return CentredNumbers(_level(levels, data[group], group))
end

_weight(::Nothing, data) = nothing
function _weight(slope::Symbol, data)
    x = data[slope]
    _check_numeric(x, slope)
    i = findfirst(!isfinite, x)
    i === nothing || throw(
        DomainError(x[i], "`$slope` is not finite in row $i")
    )
    return Vector{Float64}(x)
end

function _check_numeric(x, column)
    eltype(x) <: Real || throw(
        ArgumentError(
            "`$column` has to be a column of numbers, and it holds " *
                "$(eltype(x)) values"
        )
    )
    return nothing
end

# Which level each row is in.
function _level(levels, x, column)
    index = Dict(level => i for (i, level) in enumerate(levels))
    i = findfirst(v -> !haskey(index, v), x)
    i === nothing || throw(
        ArgumentError(
            "`$column` is `$(x[i])` in row $i, which is not one of its " *
                "known values: " * _list(levels)
        )
    )
    return Int[index[v] for v in x]
end

# The first few of a list, for an error message.
function _list(values)
    shown = join(("`$v`" for v in Iterators.take(values, 10)), ", ")
    more = length(values) - 10
    return more > 0 ? "$shown and $more more" : shown
end

labels(p::Coefficients) = p.names
_has_intercept(p::Coefficients) = "(Intercept)" in first(labels(p), 1)
_slopes(p::Coefficients) = labels(p)[(1 + _has_intercept(p)):end]
_public_labels(part) = labels(part)
_public_labels(p::Coefficients) = _if_any(_slopes(p), _slopes(p))
_if_any(slopes, x) = isempty(slopes) ? (;) : (; coef = x)
labels(p::Groups) = p.levels

# What the numbers of each term stand for, which a fit passes on. For the
# coefficients that includes the group that others are compared with, as the
# name alone would be the same for another.
_meaning(terms::NamedTuple) = _apart(map(_meaning, terms))
function _meaning(p::Coefficients)
    each = p.names .* p.compared
    return _if_any(_slopes(p), each[(1 + _has_intercept(p)):end])
end
_meaning(p::Union{Groups, Centred}) = labels(p)
_meaning(part) = nothing
function _compared(t)
    bases = filter(!isnothing, map(_base, _factors(t)))
    text = isempty(bases) ? "" : " (against $(join(bases, " & ")))"
    return fill(text, width(t))
end
_factors(t) = Any[t]
_factors(t::InteractionTerm) = collect(Any, t.terms)
_base(t) = nothing
function _base(t::CategoricalTerm)
    column = _column_of_level(t)
    i = findfirst(level -> column[level] == 0, t.contrasts.levels)
    return i === nothing ? nothing : "$(t.sym): $(t.contrasts.levels[i])"
end
labels(p::Centred) = labels(p.groups)

parameters(p::Coefficients) = merge(
    _has_intercept(p) ? (; intercept = Parameter()) : (;),
    _if_any(_slopes(p), Parameter(length(_slopes(p))))
)
parameters(p::Groups) =
    (σ = _spread(p), z = Parameter(length(p.levels)))
_spread(p::Groups) = p.separate ? Parameter(length(p.levels); lower = 0) :
    Parameter(; lower = 0)
parameters(p::Centred) = (
    σ = Parameter(; lower = 0),
    level = Parameter(length(p.groups.levels); prior = AroundIntercept()),
)

model_priors(::Coefficients) = ()
model_priors(::Groups) = (:z,)
model_priors(::Centred) = (:level,)

# The path to each parameter of a part whose prior is part of the model.
function _drawn(p, name)
    said, ps = model_priors(p), parameters(p)
    said === () && return []
    said === nothing && return _undrawn(p, ps, name)
    i = findfirst(!in(keys(ps)), said)
    i === nothing || throw(
        ArgumentError(
            "`model_priors` of `$name` has `$(said[i])`, and its parameters " *
                "are " * _list(keys(ps))
        )
    )
    return [(k,) for k in said]
end
# A guess could be wrong without a message, so a term with arrays has to say.
function _undrawn(p, ps, name)
    arrays = [k for (k, x) in pairs(ps) if !(x isa Parameter{0})]
    isempty(arrays) || throw(
        ArgumentError(
            "the term `$name` does not say whether the prior of " *
                _list(arrays) * " is part of the model. The package that it " *
                "is from needs a method of " *
                "`ComposableFormulas.model_priors` for $(nameof(typeof(p)))"
        )
    )
    return []
end
_drawn_in(terms) = [
    (name, path...) for (name, term) in pairs(terms)
        for path in _drawn(term, name)
]

# == the intercept beside the slopes ==

# The intercept and the slopes are one part of the formula, `coef`, and one
# vector while the numbers are worked out, as that has the faster gradients. An
# intercept alone is a number. The parameters have the two apart, and `coef` is
# then the slopes. It is always the first part.
_apart(each) = haskey(each, :coef) ? merge(each.coef, Base.tail(each)) : each
_parameters_of(terms) = _apart(map(parameters, terms))

# From the parameters to those of each part, also for sizes. Inside a term
# whose parameters have formulas, they have an intercept and slopes as well.
@inline _join(E, θ) = NamedTuple{keys(E.parts)}(
    _join_all(values(E.parts), values(_in_one(θ)))
)
_join_all(::Tuple{}, ::Tuple{}) = ()
_join_all(parts::Tuple, each::Tuple) = (
    _join_part(first(parts), first(each)),
    _join_all(Base.tail(parts), Base.tail(each))...,
)
_join_part(part, θ) = θ
@inline function _in_one(θ)
    haskey(θ, :intercept) || return θ
    haskey(θ, :coef) ||
        return merge((; coef = θ.intercept), Base.tail(θ))
    coef = _stack(θ.intercept, θ.coef)
    return merge((; coef), Base.tail(Base.tail(θ)))
end
_stack(intercept, slopes) = vcat(intercept, slopes)
_stack(::Shape{0}, slopes::Shape{1}) = Shape((1 + only(slopes.size),))

# And back.
function _to_public(E, θ)
    each = map(_split_part, E.parts, θ)
    haskey(E.parameters, :intercept) || return each
    haskey(E.parameters, :coef) ||
        return merge((; intercept = each.coef), Base.tail(each))
    intercept, coef = first(each.coef), each.coef[2:end]
    return merge((; intercept, coef), Base.tail(each))
end
_split_part(part, θ) = θ

# In place of a prior for `level`, as it depends on two other parameters.
struct AroundIntercept end

row_effects(::InterceptAlone, intercept) = intercept
row_effects(::InterceptInLevels, intercept) = zero(intercept)
row_effects(p::CoefficientNumbers{Tuple{}}, β) = p.X * β
function row_effects(p::CoefficientNumbers, β)
    padded = vcat(zero(eltype(β)), β)
    return _add_indexed(p.X * β[p.columns], p.indexed, padded)
end
_add_indexed(x, ::Tuple{}, padded) = x
function _add_indexed(x, terms::Tuple, padded)
    (; at, weight) = first(terms)
    return _add_indexed(_plus(x, padded, at, weight), Base.tail(terms), padded)
end
# The gradient of a comprehension is faster than that of `padded[at]`, except
# for the tracked arrays of ReverseDiff.
_plus(x, padded, at, weight) = x .+ _weighted(padded[at], weight)
_plus(x::Vector, padded, at, ::Nothing) =
    [x[i] + padded[at[i]] for i in eachindex(x)]
# The weights are applied apart, as Enzyme refuses constant weights beside the
# parameters in one comprehension.
_plus(x::Vector, padded, at, weight) =
    x .+ _weighted([padded[i] for i in at], weight)
row_effects(p::CentredNumbers, θ) = θ.level[p.level]
# Left as a broadcast, so that the sum of all terms runs as one loop.
row_effects(p::GroupNumbers, θ) =
    Base.broadcasted(
    *, _in_row(θ.σ, p.level), _weighted(θ.z[p.level], p.weight)
)
_in_row(σ, level) = σ
_in_row(σ::AbstractVector, level) = σ[level]
# Multiplied here and not in the broadcast, as Enzyme needs runtime activity
# for a constant array stored beside the parameters.
_weighted(z, ::Nothing) = z
_weighted(z, weight) = z .* weight

# == a centred group ==

# How a fit works on the levels when only some are centred. Its vector has the
# levels that are, and then `z` for the others, whose `level` is
# `intercept + σ * z`. This stands in `held` for the levels.
struct Mixed
    "The place of each level in the vector."
    at::Vector{Int}
    "1 for a level that is centred, and 0 for one that is not."
    centred::Vector{Float64}
    "1 for a level that is not centred, and 0 for one that is."
    other::Vector{Float64}
end
function Mixed(which)
    order = [findall(which); findall(!, which)]
    return Mixed(invperm(order), Float64.(which), Float64.(.!which))
end

_read(p::Shape{1}, held::Mixed, x, i) = x[(i - 1) .+ held.at], i + only(p.size)

# `held`, with what a fit works on for the parts where that is not the
# parameters: the covariates of `qr`, and a group that is centred in part.
_hold(terms, ps, priors) = NamedTuple{keys(terms)}(
    map(keys(terms), values(terms)) do name, term
        term isa Coefficients && return _hold_part(term, ps, priors)
        return _hold_part(term, ps[name], _given(priors, name))
    end
)
_hold_part(term, ps, given) = _held(ps, given)
function _hold_part(term::Centred, ps, given)
    held = _held(ps, given)
    held.level === nothing && !all(term.which) || return held
    return merge(held, (; level = Mixed(term.which)))
end

# The parameters, from what a fit works on.
function _to_parameters(E, θ)
    haskey(θ, :coef) || return θ
    coef = _turn(E.held.coef, θ.coef)
    # How far the intercept is from the one at the average covariates.
    shift = _shift(E.held.coef, coef, θ.coef)
    each = _settle(
        values(E.parts), values(E.held), values(θ), first(coef), shift
    )
    return merge(NamedTuple{keys(θ)}(each), (; coef))
end
_shift(held, coef, x) = nothing
# No shift without an intercept to estimate, as a fit then has no average.
_shift(held::Rotated, coef, x) =
    held.has_average ? first(coef) - first(x) : zero(eltype(coef))

_settle(::Tuple{}, ::Tuple{}, ::Tuple{}, intercept, shift) = ()
_settle(parts::Tuple, held::Tuple, each::Tuple, intercept, shift) = (
    _levels(first(parts), first(held), first(each), intercept, shift),
    _settle(
        Base.tail(parts), Base.tail(held), Base.tail(each), intercept, shift
    )...,
)
_levels(part, held, θ, intercept, shift) = θ
_levels(::CentredNumbers, held, θ, intercept, shift) =
    (; θ.σ, level = _level_of(held.level, θ, intercept, shift))
_level_of(held, θ, intercept, shift) = θ.level
_level_of(::Nothing, θ, intercept, shift) = _shifted(θ.level, shift)
function _level_of(held::Mixed, θ, intercept, shift)
    # Each product has one constant array, as Enzyme needs runtime activity
    # for one in a longer broadcast.
    centred = _shifted(θ.level, shift) .* held.centred
    return centred .+ ((intercept .+ θ.σ .* θ.level) .* held.other)
end
_shifted(level, ::Nothing) = level
_shifted(level, shift) = level .+ shift

_is_centred(E) = _any_centred(values(E.parts))
_any_centred(::Tuple{}) = false
_any_centred(parts::Tuple) =
    first(parts) isa CentredNumbers || _any_centred(Base.tail(parts))

# The log density of the centred levels around the intercept, or 0 for no such
# group. The others have a prior on `z`.
_centred_logprior(E, θ) =
    _sum_levels(values(E.parts), values(E.held), values(θ), θ)
_sum_levels(::Tuple{}, ::Tuple{}, ::Tuple{}, θ) = 0.0
_sum_levels(parts::Tuple, held::Tuple, each::Tuple, θ) =
    first(parts) isa CentredNumbers ?
    _around(first(each), first(θ.coef), first(held).level) :
    _sum_levels(Base.tail(parts), Base.tail(held), Base.tail(each), θ)
_around((; σ, level), intercept, held) =
    _normal(σ, length(level), sum(abs2, level .- intercept))
_around((; σ, level), intercept, held::Mixed) = _normal(
    σ, sum(held.centred), sum(abs2.(level .- intercept) .* held.centred)
)
function _normal(σ, n, squares)
    σ > 0 || return oftype(float(σ + squares), -Inf)
    return -n * (log(σ) + log(2π) / 2) - squares / (2 * σ^2)
end
