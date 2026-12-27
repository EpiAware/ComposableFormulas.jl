@doc raw"""
Gives each parameter of a formula a prior, as a Distributions.jl distribution.
"""
module ComposableFormulasDistributionsExt

using ComposableFormulas: ComposableFormulas, Effects, Shape, _default_priors,
    _shapes, _size_text
using Distributions: Distribution, Normal, Uniform, Univariate,
    UnivariateDistribution, truncated

function ComposableFormulas.priors(E::Effects)
    (; priors, readers) = E.info
    return NamedTuple(
        name => _prior(
            _shapes(part), get(priors, name, nothing),
            _default_priors(readers[name]), name
        ) for (name, part) in pairs(E.parts)
    )
end

function _prior(shapes::NamedTuple, given, defaults, name)
    all = given === nothing ? defaults : merge(defaults, given)
    return NamedTuple(
        k => _prior(s, get(all, k, nothing), (;), "$name.$k")
            for (k, s) in pairs(shapes)
    )
end
_prior(s::Shape, given, defaults, name) =
    _checked(s, given === nothing ? _default(s) : given, name)

# The default for each range, on the scale of the link.
function _default(s::Shape)
    (; lower, upper) = s
    isfinite(lower) && isfinite(upper) && return Uniform(lower, upper)
    isfinite(lower) || isfinite(upper) || return Normal(0, 1)
    return truncated(
        Normal(0, 0.5); lower = isfinite(lower) ? lower : nothing,
        upper = isfinite(upper) ? upper : nothing
    )
end

# One number has one prior, and an array one for each element or one for all.
_checked(s::Shape{0}, given, name) = _one(s, given, name)
_checked(s::Shape, given, name) = _several(s, given, name)

const _Element = Union{UnivariateDistribution, Real}
function _one(s::Shape, given::_Element, name)
    _check_range(s, given, name)
    return given
end
function _several(s::Shape, given::UnivariateDistribution, name)
    _check_range(s, given, name)
    return fill(given, s.size)
end
# Numbers are fixed.
const _Elements = Union{
    AbstractArray{<:Distribution{Univariate}}, AbstractArray{<:Real},
}
function _several(s::Shape, given::_Elements, name)
    _check_size(s, given, name)
    foreach(g -> _check_range(s, g, name), given)
    return given
end
function _several(s::Shape, given::Distribution, name)
    _check_size(s, given, name)
    return given
end
_one(::Shape, given, name) = throw(
    ArgumentError(
        "the prior for `$name` has to be a distribution, or a number to " *
            "hold it fixed"
    )
)
_several(s::Shape, given, name) = throw(
    ArgumentError(
        "the prior for `$name` has to be a distribution, an array of " *
            "$(_size_text(s.size)) distributions, or an array of " *
            "$(_size_text(s.size)) numbers to hold it fixed"
    )
)

_check_size(s, given, name) = size(given) == s.size || throw(
    DimensionMismatch(
        "the prior for `$name` has size $(_size_text(size(given))), and " *
            "needs $(_size_text(s.size))"
    )
)
function _check_range(s, given, name)
    lower, upper = _ends(given)
    lower >= s.lower && upper <= s.upper || throw(
        ArgumentError(
            "`$name` cannot go " * _range_text(s) * ", and its prior does. " *
                "Truncate it, as in " * _truncated_text(s)
        )
    )
    return nothing
end
_range_text(s) = isfinite(s.upper) ?
    "below $(_text(s.lower)) or above $(_text(s.upper))" :
    "below $(_text(s.lower))"
_truncated_text(s) = isfinite(s.upper) ?
    "`truncated(prior, $(_text(s.lower)), $(_text(s.upper)))`" :
    "`truncated(prior; lower = $(_text(s.lower)))`"
_text(x) = isinteger(x) ? string(Int(x)) : string(x)
_ends(x::Real) = (x, x)
_ends(d) = (minimum(d), maximum(d))

end
