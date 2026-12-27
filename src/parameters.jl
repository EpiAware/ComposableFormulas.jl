# The size and range of one parameter. A part of a formula has one of these, or
# a named tuple of them, and checking, reading and priors all work from it.
struct Shape{N}
    size::Dims{N}
    lower::Float64
    upper::Float64
end
_line(n...) = Shape(n, -Inf, Inf)
_spread() = Shape((), 0.0, Inf)

# == checking the parameters of a call ==

_check(::Shape{0}, x::Real, name) = nothing
_check(::Shape{0}, x, name) =
    throw(ArgumentError("`$name` has to be one number"))
function _check(s::Shape{N}, x, name) where {N}
    x isa AbstractArray{<:Any, N} || throw(
        ArgumentError("`$name` needs " * _array_text(s))
    )
    size(x) == s.size || throw(
        DimensionMismatch(
            "`$name` has size $(_size_text(size(x))), and the formula needs " *
                _size_text(s.size)
        )
    )
    return nothing
end
function _check(shapes::NamedTuple{K}, θ, name) where {K}
    _has_names(θ, Val(K)) || throw(
        ArgumentError("`$name` needs " * _shape_text(shapes))
    )
    map((s, x, k) -> _check(s, x, "$name.$k"), values(shapes), values(θ[K]), K)
    return nothing
end
_has_names(θ, ::Val) = false
_has_names(::NamedTuple{A}, ::Val{K}) where {A, K} =
    length(A) == length(K) && all(in(A), K)

_size_text(size) = join(size, " × ")
_array_text(s::Shape{1}) = "a vector of length $(only(s.size))"
_array_text(s::Shape) = "an array of size " * _size_text(s.size)
_shape_text(::Shape{0}) = "1 number"
_shape_text(s::Shape) =
    s.size == (1,) ? "[1 number]" : "[$(_size_text(s.size)) numbers]"
_shape_text(shapes::NamedTuple) = string(
    "(", length(shapes) == 1 ? "; " : "",
    join(("$k = $(_shape_text(s))" for (k, s) in pairs(shapes)), ", "), ")"
)

# == reading them from one vector ==

# The numbers among the priors, which a fit holds fixed, with an entry for
# every parameter that is `nothing` for one to estimate.
_held(::Shape, given) = _number(given)
_held(shapes::NamedTuple{K}, given) where {K} = NamedTuple{K}(
    map(k -> _number(_given(given, k)), K)
)
_given(::Nothing, k) = nothing
_given(given::NamedTuple, k) = get(given, k, nothing)
_number(x::Real) = x
_number(x::AbstractArray{<:Real}) = collect(float(x))
_number(x) = nothing

# The parameters from one vector that holds those that are estimated, in the
# order of the formula.
_unflatten(E::Effects{N}, x) where {N} = NamedTuple{N}(
    first(_take(map(_shapes, values(E.parts)), values(E.held), x, 1))
)
_take(::Tuple{}, ::Tuple{}, x, i) = (), i
function _take(shapes::Tuple, held::Tuple, x, i)
    θ, j = _read(first(shapes), first(held), x, i)
    rest, k = _take(Base.tail(shapes), Base.tail(held), x, j)
    return (θ, rest...), k
end

function _read(shapes::NamedTuple{K}, held::NamedTuple{K}, x, i) where {K}
    θ, j = _take(values(shapes), values(held), x, i)
    return NamedTuple{K}(θ), j
end
_read(::Shape{0}, ::Nothing, x, i) = x[i], i + 1
function _read(s::Shape{1}, ::Nothing, x, i)
    n = only(s.size)
    return x[i:(i + n - 1)], i + n
end
function _read(s::Shape, ::Nothing, x, i)
    n = prod(s.size)
    return reshape(x[i:(i + n - 1)], s.size), i + n
end
_read(::Shape, held::Real, x, i) = held, i
# A copy, as Enzyme needs runtime activity for a constant array of the caller
# beside the parameters.
_read(::Shape, held::AbstractArray, x, i) = copy(held), i
