# The terms of this package: fixed effects, and groups that are similar to each
# other. Both use the functions of `terms.jl`, as a term of another package does.

struct Fixed
    term::Any
    levels::Dict{Symbol, Vector}
    numeric::Vector{Symbol}
end

struct FixedNumbers
    X::Matrix{Float64}
end

struct Groups
    slope::Union{Nothing, Symbol}
    group::Symbol
    levels::Vector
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
    names = labels(p)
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

function at_rows(p::Groups, data)
    level = _level(p.levels, data[p.group], p.group)
    return GroupNumbers(level, _weight(p.slope, data))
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

parameters(p::Fixed) = Parameter(length(labels(p)))
parameters(p::Groups) =
    (σ = Parameter(; lower = 0), z = Parameter(length(p.levels)))

row_effects(p::FixedNumbers, β) = p.X * β
# Left as a broadcast, so that the sum of all terms runs as one loop.
row_effects(p::GroupNumbers, θ) =
    Base.broadcasted(*, θ.σ, _weighted(θ.z[p.level], p.weight))
# Multiplied here and not in the broadcast, as Enzyme needs runtime activity
# for a constant array stored beside the parameters.
_weighted(z, ::Nothing) = z
_weighted(z, weight) = z .* weight
