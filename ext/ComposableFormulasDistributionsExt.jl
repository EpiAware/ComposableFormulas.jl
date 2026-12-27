@doc raw"""
Gives each parameter of a formula a prior, as a Distributions.jl distribution.
"""
module ComposableFormulasDistributionsExt

using ComposableFormulas: ComposableFormulas, Effects, FixedNumbers,
    GroupNumbers
using Distributions: Distribution, Normal, Univariate,
    UnivariateDistribution, truncated

# The default for each parameter, on the scale of the link.
_defaults(::FixedNumbers) = Normal(0, 1)
_defaults(::GroupNumbers) =
    (σ = truncated(Normal(0, 0.5); lower = 0), z = Normal(0, 1))

function ComposableFormulas.priors(E::Effects)
    given = E.info.priors
    return NamedTuple(
        name => _part(part, get(given, name, (;)), name)
            for (name, part) in pairs(E.parts)
    )
end

_part(p::FixedNumbers, ::@NamedTuple{}, name) =
    _vector(_defaults(p), size(p.X, 2), name)
_part(p::FixedNumbers, given, name) = _vector(given, size(p.X, 2), name)
function _part(p::GroupNumbers, given::NamedTuple, name)
    (; σ, z) = merge(_defaults(p), given)
    return (σ = _positive(σ, "$name.σ"), z = _vector(z, p.n, "$name.z"))
end

# One prior for each element, or one for them all.
_vector(prior::UnivariateDistribution, n, name) = fill(prior, n)
_vector(prior::AbstractVector{<:Distribution{Univariate}}, n, name) =
    (_check_length(prior, n, name); prior)
function _vector(prior::Distribution, n, name)
    size(prior) == (n,) || _throw_length(size(prior), n, name)
    return prior
end
# Numbers are fixed.
_vector(value::AbstractVector{<:Real}, n, name) =
    (_check_length(value, n, name); value)
_vector(given, n, name) = throw(
    ArgumentError(
        "the prior for `$name` has to be a distribution, a vector of $n " *
            "distributions, or a vector of $n numbers to hold it fixed"
    )
)

_check_length(x, n, name) =
    length(x) == n || _throw_length(length(x), n, name)
_throw_length(size, n, name) = throw(
    DimensionMismatch("the prior for `$name` has size $size, and needs $n")
)

function _positive(prior::UnivariateDistribution, name)
    minimum(prior) >= 0 || throw(
        ArgumentError(
            "`$name` is a spread, so its prior cannot go below 0. Truncate " *
                "it, as in `truncated(Normal(0, 1); lower = 0)`"
        )
    )
    return prior
end
_positive(value::Real, name) = value >= 0 ? value :
    throw(DomainError(value, "`$name` is a spread, so it cannot be below 0"))
_positive(given, name) = throw(
    ArgumentError(
        "the prior for `$name` has to be a distribution, or a number to " *
            "hold it fixed"
    )
)

end
