# Each part of a formula comes as a pair. A reader, `Fixed` or `Groups`, holds
# names and levels and turns a table into numbers. Its numbers, `FixedNumbers`
# or `GroupNumbers`, are all that is needed to work out the effects.

abstract type Reader end

struct Fixed <: Reader
    term::Any
    levels::Dict{Symbol, Vector}
    numeric::Vector{Symbol}
end

struct FixedNumbers
    X::Matrix{Float64}
end

struct Groups <: Reader
    slope::Union{Nothing, Symbol}
    group::Symbol
    levels::Vector
end

struct GroupNumbers{W <: Union{Nothing, Vector{Float64}}}
    level::Vector{Int}
    n::Int
    weight::W
end

# The numbers of one part for the rows of `data`.
function _numbers(p::Fixed, data)
    for (column, levels) in p.levels
        _level(levels, data[column], column)
    end
    foreach(column -> _check_numeric(data[column], column), p.numeric)
    names = _names(p)
    # StatsModels gives no columns when there are no rows.
    isempty(first(data)) && return FixedNumbers(zeros(0, length(names)))
    X = modelcols(p.term, data)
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
    return FixedNumbers(Matrix{Float64}(X))
end

function _numbers(p::Groups, data)
    level = _level(p.levels, data[p.group], p.group)
    return GroupNumbers(level, length(p.levels), _weight(p.slope, data))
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

# The names of the parameters of one part, in order.
_names(p::Fixed) = vcat(String[], coefnames(p.term))
_names(p::Groups) = p.levels

# The effects of one part, left as a broadcast so that the sum of all parts
# runs as one loop.
function _values(p::FixedNumbers, β, name)
    _check_vector(β, size(p.X, 2), name)
    return p.X * β
end
function _values(p::GroupNumbers, θ, name)
    θ isa NamedTuple && issetequal(keys(θ), (:σ, :z)) || throw(
        ArgumentError(
            "`$name` needs `(σ = ..., z = ...)`, with $(p.n) numbers in `z`"
        )
    )
    _check_vector(θ.z, p.n, "$name.z")
    _refuse_own_derivative(θ.σ)
    return Base.broadcasted(*, θ.σ, _weighted(θ.z[p.level], p.weight))
end
# Multiplied here and not in the broadcast, as Enzyme needs runtime activity
# for a constant array stored beside the parameters.
_weighted(z, ::Nothing) = z
_weighted(z, weight) = z .* weight

function _check_vector(x, n, name)
    x isa AbstractVector || throw(
        ArgumentError("`$name` has to be a vector of length $n")
    )
    length(x) == n || throw(
        DimensionMismatch(
            "`$name` has length $(length(x)), and the formula needs $n"
        )
    )
    _refuse_own_derivative(x)
    return nothing
end

# Enzyme forward can take a constant for its own derivative before a call
# reaches this package, and then gives a wrong gradient. The EnzymeCore
# extension has a rule here that throws. `donotdelete` keeps the call.
@noinline _refuse_own_derivative(x) = (Base.donotdelete(x); nothing)
