@doc raw"""
Terms over time, from the blocks of ComposableTimeSeries.jl.
"""
module ComposableFormulasComposableTimeSeriesExt

using ComposableFormulas: ComposableFormulas, Reader, Shape, ar, arima, block,
    ets, gp, rw, _level, _line
using ComposableTimeSeries: AR, ARIMA, ETS, HSGP, RandomWalk, nnoise,
    parameter_space, replicate, simulate, Sum, _PartialAutocorrelations
using Distributions: LogNormal
using StatsModels: ConstantTerm, FunctionTerm, Term
using TransformVariables: as, dimension, transform

ComposableFormulas.block(::typeof(rw), n) = RandomWalk()
ComposableFormulas.block(::typeof(ar), n, p = 1) = AR(p; stationary = true)
ComposableFormulas.block(::typeof(arima), n, p, d, q) =
    ARIMA(p, d, q; stationary = true)
ComposableFormulas.block(::typeof(ets), n) = ETS(:A, :A, :N)
ComposableFormulas.block(::typeof(gp), n, m = n) = HSGP(_matern32; m, n)

# The spectral density of the Matérn 3/2 kernel.
_matern32(ξ) = 4 * 3^(3 // 2) / (3 + (2π * ξ)^2)^2

# The names and steps of one series, and how it reads a table.
struct Series <: Reader
    f::Any
    numbers::Any
    column::Symbol
    steps::AbstractRange
    group::Union{Nothing, Symbol}
    levels::Vector
end

struct SeriesNumbers{B, S <: NamedTuple, P <: NamedTuple, E <: NamedTuple}
    block::B
    shapes::S
    # The parameters that a map takes to those of the block, with their maps.
    partial::P
    # The parameters of the block that have no elements.
    empty::E
    # The place of each row among the values, which have a row for each group
    # and a column for each step.
    at::Vector{Int}
end

ComposableFormulas._shapes(p::SeriesNumbers) = p.shapes
ComposableFormulas._default_priors(p::Series) = _defaults(p.f)
_defaults(f) = (;)
_defaults(::typeof(gp)) = (; ℓ = LogNormal(log(5), 0.5))

ComposableFormulas._names(p::Series) = p.group === nothing ?
    NamedTuple{(p.column,)}((p.steps,)) :
    NamedTuple{(p.column, p.group)}((p.steps, p.levels))

# == reading the term ==

function ComposableFormulas._series(t::FunctionTerm, known)
    columns = [a.sym for a in t.args if a isa Term]
    settings = [a.n for a in t.args if a isa ConstantTerm]
    length(columns) + length(settings) == length(t.args) &&
        length(columns) in (1, 2) || throw(
        ArgumentError(
            "`$(t.exorig)` needs the column with the time, then a group if " *
                "there is one, then numbers"
        )
    )
    column, group = first(columns), get(columns, 2, nothing)
    steps = _steps(known[column], column)
    levels = group === nothing ? [nothing] : unique(known[group])
    b = _block(t, length(steps), settings)
    numbers = _series_numbers(b, length(steps), group === nothing ? 0 : length(levels), t)
    name = Symbol(join((nameof(t.f), columns...), "_"))
    return name => Series(t.f, numbers, column, steps, group, levels)
end

function _block(t, n, settings)
    hasmethod(block, typeof((t.f, n, settings...))) || throw(
        ArgumentError(
            "`$(t.exorig)` has the wrong number of settings after its " *
                "columns, $(length(settings)). See the help of `$(t.f)`"
        )
    )
    return block(t.f, n, settings...)
end

# Every step from the first to the last.
function _steps(x, column)
    hasmethod(-, Tuple{eltype(x), eltype(x)}) || throw(
        ArgumentError(
            "`$column` has to be a number or a date, as it is the time of " *
                "a series, and it holds $(eltype(x)) values"
        )
    )
    u = sort(unique(x))
    gap = length(u) > 1 ? minimum(diff(u)) : oneunit(first(u) - first(u))
    for v in u
        _step(v, first(u), gap) === nothing && throw(
            ArgumentError(
                "`$column` is not evenly spaced. Its smallest gap is $gap, " *
                    "and $v is not a whole number of those from " *
                    "$(first(u)). Give every step in `levels`"
            )
        )
    end
    return range(first(u); step = gap, length = _step(last(u), first(u), gap))
end
# The step that `v` is, or `nothing` when it falls between two.
function _step(v, start, gap)
    distance = (v - start) / gap
    step = round(Int, distance)
    return abs(distance - step) < 1.0e-6 ? step + 1 : nothing
end

# == the numbers ==

function _series_numbers(b, n, S, t)
    b isa Sum && throw(
        ArgumentError(
            "`$(t.exorig)` is a sum of series, which each need their own " *
                "draws. Write them as separate terms"
        )
    )
    many, space = S == 0 ? (b, parameter_space(b)) : _many(b, S)
    all_shapes = map(_shape, space)
    isempty_shape(k) = 0 in all_shapes[k].size
    used = filter(!isempty_shape, keys(space))
    shapes = merge(all_shapes[used], _draws(b, n, S, t))
    partial = filter(k -> space[k] isa _PartialAutocorrelations, used)
    empty = filter(isempty_shape, keys(space))
    return SeriesNumbers(
        many, shapes, space[partial], map(s -> zeros(s.size), all_shapes[empty]),
        Int[]
    )
end

# The size and range of one parameter, from its transformation.
_shape(t::_PartialAutocorrelations) = Shape((t.p,), -1.0, 1.0)
function _shape(t)
    space = as((; value = t))
    at(x) = transform(space, fill(x, dimension(space))).value
    ends = (at(-Inf)..., at(Inf)...)
    return Shape(
        size(at(0.0)), Float64(minimum(ends; init = Inf)),
        Float64(maximum(ends; init = -Inf))
    )
end

# The standard draws, `z`, that the block takes, with a row for each of `S`
# groups, or none for a series without a group.
function _draws(b, n, S, t)
    k = nnoise(b)
    k == 0 && return (;)
    k == 1 && return (; z = S == 0 ? _line(n) : _line(S, n))
    S == 0 && return (; z = _line(k, n))
    throw(
        ArgumentError(
            "`$(t.exorig)` takes $k draws for each step, and such a series " *
                "cannot have one for each group"
        )
    )
end

# A block for a series in each group, run one by one. `K` names the parameters
# that have a row for each group.
struct Each{K, B}
    block::B
end
Each{K}(block) where {K} = Each{K, typeof(block)}(block)

# ComposableTimeSeries runs the groups together where it can. It cannot for a
# block with several states, and Enzyme needs runtime activity for a block
# whose parameters stand in for its draws.
function _many(b, S)
    together = try
        replicate(b, S)
    catch e
        e isa ArgumentError || rethrow()
        return Each{(:z,)}(b), parameter_space(b)
    end
    space = parameter_space(together)
    nnoise(b) == 0 || return together, space
    one = parameter_space(b)
    own = filter(k -> _shape(space[k]).size != _shape(one[k]).size, keys(space))
    return Each{own}(b), space
end

function ComposableFormulas._numbers(p::Series, data)
    n = length(p.steps)
    group = p.group === nothing ? fill(1, length(data[p.column])) :
        _level(p.levels, data[p.group], p.group)
    start, gap = first(p.steps), step(p.steps)
    at = map(enumerate(data[p.column])) do (i, v)
        j = _step(v, start, gap)
        j !== nothing && 1 <= j <= n || throw(
            ArgumentError(
                "`$(p.column)` is `$v` in row $i, which is not one of its " *
                    "steps, from $start to $(last(p.steps)). Include it in " *
                    "`levels` when building the effects"
            )
        )
        group[i] + (j - 1) * length(p.levels)
    end
    q = p.numbers
    return SeriesNumbers(q.block, q.shapes, q.partial, q.empty, at)
end

# == the values ==

function ComposableFormulas._values(p::SeriesNumbers, θ)
    path = _run(p.block, _parameters(p, θ), _z(θ))
    return _centred(path)[p.at]
end

_z(θ) = haskey(θ, :z) ? θ.z : nothing
_run(b, θ, z) = simulate(b, θ, z)
function _run(b::Each{K}, θ, z) where {K}
    paths = map(axes(θ[first(K)], 1)) do i
        own = merge(θ, map(x -> x[i, :], NamedTuple{K}(θ)))
        simulate(b.block, own, _z(own))
    end
    return permutedims(reduce(hcat, paths))
end

# Partial autocorrelations become the coefficients of the block. The empty
# arrays are copied, as Enzyme needs runtime activity for a constant one beside
# the parameters.
function _parameters(p::SeriesNumbers{<:Any, <:Any, P}, θ) where {P}
    K = fieldnames(P)
    coefficients = map(
        (t, r) -> transform(t, atanh.(r)), p.partial, NamedTuple{K}(θ)
    )
    return merge(θ, coefficients, map(copy, p.empty))
end

_centred(f::AbstractVector) = f .- sum(f) / length(f)
_centred(f::AbstractMatrix) = f .- sum(f; dims = 2) ./ size(f, 2)

end
