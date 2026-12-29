@doc raw"""
    priors(E)

The prior of each parameter of the predictor `E`, in the shape of the
parameters.

They are on the scale of the link, and unless `predictor` was given others:

- `Normal(0, 1)` for a number that can take any value: the intercept, each
  coefficient, and each `z`, which makes groups similar to each other.
- half of a `Normal(0, 0.5)` for a number above 0, such as `σ`, how much groups
  differ.
- `Uniform` for a number between two others.
- the one that the term gives, if it has its own.
- `nothing` for the `level` of a `centred` group, whose prior is
  `Normal(intercept, σ)`.

This needs Distributions.jl loaded.

# Arguments
- `E`: the predictor, from [`predictor`](@ref).

# Examples

```jldoctest
using ComposableFormulas: predictor, priors
using StatsModels, Distributions

table = [(; place) for place in (:north, :south)]
R = predictor(
    @formula(log(R) ~ 1 + (1 | place)), table;
    priors = (; place = (; σ = Exponential(0.2)))
)
mean(priors(R).place.σ)

# output

0.2
```
"""
function priors end

# One prior for every element of an array. A fit is faster with the one than
# with an array of them, so it is kept as it was given.
struct ForEach{D, N}
    prior::D
    size::Dims{N}
end
# The same as `priors`, with a `ForEach` where one prior was given.
function _priors_given end
_filled(prior) = prior
_filled(each::ForEach) = fill(each.prior, each.size)
_filled(priors::NamedTuple) = map(_filled, priors)

function _priors_hint(io, err, argtypes, kwargs)
    err.f === priors && !isempty(argtypes) && argtypes[1] <: Predictor &&
        print(io, "\nRun `using Distributions` first.")
    return nothing
end

# The names have to match, or a prior would go unused without a message.
function _check_priors(priors, ps)
    priors isa NamedTuple || throw(
        ArgumentError(
            "`priors` is a named tuple, as in `(; coef = Normal(0, 0.5))`"
        )
    )
    return _check_names(priors, ps, "")
end
function _check_names(priors, ps, path)
    known = map(k -> "$path$k", keys(ps))
    for (key, given) in pairs(priors)
        name = "$path$key"
        haskey(ps, key) || _throw_prior(name, known)
        inside = ps[key]
        inside isa NamedTuple || continue
        given isa NamedTuple || throw(
            ArgumentError(
                "the priors for `$name` are a named tuple, as in " *
                    "`$key = (; $(first(keys(inside))) = Exponential(0.2))`. " *
                    "It has " * _list(map(k -> "$name.$k", keys(inside)))
            )
        )
        _check_names(given, inside, "$name.")
    end
    return nothing
end
_throw_prior(name, known) = throw(
    ArgumentError(
        "there is a prior for `$name`, and the formula has " * _list(known)
    )
)
