# Checking parameters and reading them from one vector. Everything works from
# a `Shape`, or a named tuple of them for one term.

# The size of a `Parameter`. A call holds this and not the range, as Enzyme
# cannot copy an object that holds both arrays and single `Float64`s, and Wren
# copies the arguments of a model.
struct Shape{N}
    size::Dims{N}
end
_shape(p::Parameter) = Shape(p.size)
_shape(ps::NamedTuple) = map(_shape, ps)

# == checking the parameters of a call ==

# `name` is a symbol, or a tuple of the term and its parameter. It becomes text
# only in an error, as this runs on every call.
# Any number, as one that Reactant.jl traces is not a `Real`.
_check(::Shape{0}, x::Number, name) = _refuse_own_derivative(x)
function _check(p::Shape{N}, x::AbstractArray{<:Any, N}, name) where {N}
    size(x) == p.size || _throw_size(p, x, name)
    return _refuse_own_derivative(x)
end
_check(p::Shape, x, name) = _throw_kind(p, name)
function _check(ps::NamedTuple{K}, θ, name) where {K}
    _has_names(θ, Val(K)) || _throw_names(ps, name)
    names = map(k -> (name, k), K)
    return _check_all(values(ps), values(NamedTuple{K}(θ)), names)
end
# One at a time, as Enzyme cannot follow `foreach` over different types.
_check_all(::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
function _check_all(ps::Tuple, xs::Tuple, names::Tuple)
    _check(first(ps), first(xs), first(names))
    return _check_all(Base.tail(ps), Base.tail(xs), Base.tail(names))
end
_has_names(θ, ::Val) = false
_has_names(::NamedTuple{A}, ::Val{K}) where {A, K} =
    length(A) == length(K) && all(in(A), K)

@noinline _throw_size(p, x, name) = throw(
    DimensionMismatch(
        "`$(_name_text(name))` has size $(_size_text(size(x))), and the " *
            "formula needs $(_size_text(p.size))"
    )
)
@noinline _throw_kind(p, name) = throw(
    ArgumentError("`$(_name_text(name))` has to be " * _kind_text(p))
)
@noinline _throw_names(ps, name) = throw(
    ArgumentError("`$(_name_text(name))` needs " * _shape_text(ps))
)
_name_text(name) = string(name)
_name_text(name::Tuple) = join(name, ".")
_size_text(size) = join(size, " × ")
_kind_text(::Shape{0}) = "one number"
_kind_text(p::Shape{1}) = "a vector of length $(only(p.size))"
_kind_text(p::Shape) = "an array of size " * _size_text(p.size)
_shape_text(::Shape{0}) = "1 number"
_shape_text(p::Shape) =
    p.size == (1,) ? "[1 number]" : "[$(_size_text(p.size)) numbers]"
_shape_text(ps::NamedTuple) = string(
    "(", length(ps) == 1 ? "; " : "",
    join(("$k = $(_shape_text(p))" for (k, p) in pairs(ps)), ", "), ")"
)

# Enzyme forward can take a constant for its own derivative before a call
# reaches this package, and then gives a wrong gradient. The EnzymeCore
# extension has a rule here that throws. `donotdelete` keeps the call.
@noinline _refuse_own_derivative(x) = (Base.donotdelete(x); nothing)

# == reading them from one vector ==

# The numbers among the priors, which a fit holds fixed, with an entry for
# every parameter that is `nothing` for one to estimate. One number is held in
# an array, for the reason given at `Shape`.
struct Held{T <: Real}
    value::Vector{T}
end
_held(::Parameter, given) = _number(given)
_held(ps::NamedTuple{K}, given) where {K} =
    NamedTuple{K}(map(k -> _held(ps[k], _given(given, k)), K))
_given(::Nothing, k) = nothing
_given(given::NamedTuple, k) = get(given, k, nothing)
_number(x::Real) = Held([x])
_number(x::AbstractArray{<:Real}) = collect(float(x))
function _number(x::AbstractArray)
    any(g -> g isa Real, x) || return nothing
    numbers = Union{Float64, Nothing}[g isa Real ? g : nothing for g in x]
    return PartlyHeld(vec(numbers), nothing)
end
_number(x) = nothing

# The parameters from one vector that holds those that are estimated, in the
# order of the formula.
_unflatten(E, x) = _to_parameters(
    E, first(_read(_join(E, E.parameters), E.held, x, firstindex(x)))
)

function _read(ps::NamedTuple{K}, held::NamedTuple{K}, x, i) where {K}
    θ, j = _take(values(ps), values(held), x, i)
    return NamedTuple{K}(θ), j
end
_take(::Tuple{}, ::Tuple{}, x, i) = (), i
function _take(ps::Tuple, held::Tuple, x, i)
    θ, j = _read(first(ps), first(held), x, i)
    rest, k = _take(Base.tail(ps), Base.tail(held), x, j)
    return (θ, rest...), k
end
_read(::Shape{0}, ::Nothing, x, i) = x[i], i + 1
function _read(p::Shape{1}, ::Nothing, x, i)
    n = only(p.size)
    return x[i:(i + n - 1)], i + n
end
function _read(p::Shape, ::Nothing, x, i)
    n = prod(p.size)
    return reshape(x[i:(i + n - 1)], p.size), i + n
end
_read(::Shape, held::Held, x, i) = only(held.value), i
# A copy, as Enzyme needs runtime activity for a constant array of the caller
# beside the parameters.
_read(::Shape, held::AbstractArray, x, i) = copy(held), i
