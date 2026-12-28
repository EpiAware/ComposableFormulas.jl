# The terms of this package: fixed effects, and groups that are similar to each
# other. Both use the functions of `terms.jl`, as those of other packages do.

struct Fixed
    term::Any
    levels::Dict{Symbol, Vector}
    numeric::Vector{Symbol}
    "Whether the levels of a centred group hold the intercept."
    centred::Bool
end
Fixed(term, levels, numeric) = Fixed(term, levels, numeric, false)

# The columns of a few numbers form a matrix `X`. A term with many groups would
# fill it with zeros, so it keeps the column that each row is in.
struct FixedNumbers{I <: Tuple}
    X::Matrix{Float64}
    "The column of `X` in the parameters."
    columns::Vector{Int}
    "The terms kept as an index."
    indexed::I
end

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
end

struct CentredNumbers
    level::Vector{Int}
end

struct GroupNumbers{W <: Union{Nothing, Vector{Float64}}}
    level::Vector{Int}
    weight::W
end

function at_rows(p::Fixed, data)
    for (column, levels) in p.levels
        _level(levels, data[column], column)
    end
    foreach(column -> _check_numeric(data[column], column), p.numeric)
    small, columns, indexed = Any[], Int[], Any[]
    names, last = labels(p), 0
    for t in p.term.terms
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
    return FixedNumbers(X, columns, Tuple(indexed))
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

labels(p::Fixed) = vcat(String[], coefnames(p.term))
labels(p::Groups) = p.levels
labels(p::Centred) = labels(p.groups)

parameters(p::Fixed) = Parameter(length(labels(p)))
parameters(p::Groups) =
    (σ = _spread(p), z = Parameter(length(p.levels)))
_spread(p::Groups) = p.separate ? Parameter(length(p.levels); lower = 0) :
    Parameter(; lower = 0)
parameters(p::Centred) = (
    σ = Parameter(; lower = 0),
    level = Parameter(length(p.groups.levels); prior = AroundIntercept()),
)
# In place of a prior for `level`, as it depends on two other parameters.
struct AroundIntercept end

row_effects(p::FixedNumbers{Tuple{}}, β) = p.X * β
function row_effects(p::FixedNumbers, β)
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

_is_centred(E) = _any_centred(values(E.parts))
_any_centred(::Tuple{}) = false
_any_centred(parts::Tuple) =
    first(parts) isa CentredNumbers || _any_centred(Base.tail(parts))

# The log density of the levels around the intercept, or 0 for no such group.
_centred_logprior(E, θ) = _sum_levels(values(E.parts), values(θ), θ)
_sum_levels(::Tuple{}, ::Tuple{}, θ) = 0.0
_sum_levels(parts::Tuple, each::Tuple, θ) = first(parts) isa CentredNumbers ?
    _around(first(each), first(θ.fixed)) :
    _sum_levels(Base.tail(parts), Base.tail(each), θ)
function _around((; σ, level), intercept)
    σ > 0 || return oftype(float(σ + intercept), -Inf)
    squares = sum(abs2, level .- intercept)
    return -length(level) * (log(σ) + log(2π) / 2) - squares / (2 * σ^2)
end
