@doc raw"""
    priors(E)

The prior of each parameter of the effects `E`, in the shape of the
parameters.

They are on the scale of the link, and unless `effects` was given others:

- `Normal(0, 1)` for each fixed effect, the intercept included.
- half of a `Normal(0, 0.5)` for each `σ`, how much groups differ.
- `Normal(0, 1)` for each `z`, which makes the groups similar to each other.

This needs Distributions.jl loaded.

# Arguments
- `E`: the effects, from [`effects`](@ref).

# Examples

```jldoctest
using ComposableFormulas, StatsModels, Distributions
using ComposableFormulas: priors

table = [(; place) for place in (:north, :south)]
R = effects(
    @formula(log(R) ~ 1 + (1 | place)), table;
    priors = (; place = (; σ = Exponential(0.2)))
)
mean(priors(R).place.σ)

# output

0.2
```
"""
function priors end

function _priors_hint(io, err, argtypes, kwargs)
    err.f === priors && !isempty(argtypes) && argtypes[1] <: Effects &&
        print(io, "\nRun `using Distributions` first.")
    return nothing
end

# The names have to match, or a prior would go unused without a message.
function _check_priors(priors, readers)
    priors isa NamedTuple || throw(
        ArgumentError(
            "`priors` is a named tuple, as in `(; fixed = Normal(0, 0.5))`"
        )
    )
    for (name, given) in pairs(priors)
        haskey(readers, name) || _throw_prior(name, keys(readers))
        readers[name] isa Groups || continue
        given isa NamedTuple || throw(
            ArgumentError(
                "the priors for `$name` are a named tuple with `σ`, `z` or " *
                    "both, as in `$name = (; σ = Exponential(0.2))`"
            )
        )
        i = findfirst(!in((:σ, :z)), keys(given))
        i === nothing || _throw_prior(
            "$name.$(keys(given)[i])", ("$name.σ", "$name.z")
        )
    end
    return nothing
end
_throw_prior(name, known) = throw(
    ArgumentError(
        "there is a prior for `$name`, and the formula has " * _list(known)
    )
)

# The numbers among the priors, which a fit holds fixed, with an entry for
# every parameter that is `nothing` for one to estimate.
_held(::Fixed, ::Nothing) = nothing
_held(::Fixed, given) = _number(given)
_held(p::Groups, ::Nothing) = _held(p, (;))
_held(::Groups, given::NamedTuple) = (
    σ = _number(get(given, :σ, nothing)), z = _number(get(given, :z, nothing)),
)
_number(x::Real) = x
_number(x::AbstractVector{<:Real}) = collect(float(x))
_number(x) = nothing

# The parameters from one vector that holds those that are estimated, in the
# order of the formula, with `σ` before `z`.
_unflatten(E::Effects{N}, x) where {N} =
    NamedTuple{N}(_take(values(E.parts), values(E.held), x, firstindex(x)))
_take(::Tuple{}, ::Tuple{}, x, i) = ()
function _take(parts::Tuple, held::Tuple, x, i)
    θ, j = _read(first(parts), first(held), x, i)
    return (θ, _take(Base.tail(parts), Base.tail(held), x, j)...)
end

_read(p::FixedNumbers, held, x, i) = _read_vector(held, size(p.X, 2), x, i)
function _read(p::GroupNumbers, held, x, i)
    σ, j = _read_number(held.σ, x, i)
    z, k = _read_vector(held.z, p.n, x, j)
    return (; σ, z), k
end
_read_number(::Nothing, x, i) = x[i], i + 1
_read_number(held, x, i) = held, i
_read_vector(::Nothing, n, x, i) = x[i:(i + n - 1)], i + n
# A copy, as Enzyme needs runtime activity for a constant array of the caller
# beside the parameters.
_read_vector(held, n, x, i) = copy(held), i
