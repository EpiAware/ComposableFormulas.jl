@doc raw"""
Gives each parameter of a formula a prior, as a Distributions.jl distribution.
"""
module ComposableFormulasDistributionsExt

using ComposableFormulas: AroundIntercept, ComposableFormulas, Effects,
    ForEach, Parameter, _filled, _given, _size_text
using Distributions: Distribution, Normal, Uniform, Univariate,
    UnivariateDistribution, truncated

ComposableFormulas.priors(E::Effects) =
    _filled(ComposableFormulas._priors_given(E))
ComposableFormulas._priors_given(E::Effects) =
    _priors(E.info.parameters, E.info.priors, "")

_priors(ps::NamedTuple{K}, given, name) where {K} = NamedTuple{K}(
    map(k -> _priors(ps[k], _given(given, k), "$name.$k"), K)
)
# `name` starts with a dot.
_priors(p::Parameter, given, name) =
    _checked(p, something(given, p.prior, _default(p)), chopprefix(name, "."))

# The levels of a centred group have the prior `Normal(intercept, σ)`, which is
# not one distribution, so `nothing` stands for it.
_priors(::Parameter{1, AroundIntercept}, ::Nothing, name) = nothing
function _priors(
        p::Parameter{1, AroundIntercept}, given::AbstractArray{<:Real}, name
    )
    _check_size(p, given, chopprefix(name, "."))
    return given
end
_priors(::Parameter{1, AroundIntercept}, given, name) = throw(
    ArgumentError(
        "`$(chopprefix(name, "."))` has the prior `Normal(intercept, σ)`. " *
            "Give priors for the intercept, in `fixed`, and for `σ`"
    )
)

# The default for each range, on the scale of the link.
function _default(p::Parameter)
    (; lower, upper) = p
    isfinite(lower) && isfinite(upper) && return Uniform(lower, upper)
    isfinite(lower) || isfinite(upper) || return Normal(0, 1)
    return truncated(
        Normal(0, 0.5); lower = isfinite(lower) ? lower : nothing,
        upper = isfinite(upper) ? upper : nothing
    )
end

# One number has one prior, and an array one for each element or one for all.
_checked(p::Parameter{0}, given, name) = _one(p, given, name)
_checked(p::Parameter, given, name) = _several(p, given, name)

const _Element = Union{UnivariateDistribution, Real}
function _one(p::Parameter, given::_Element, name)
    _check_range(p, given, name)
    return given
end
function _several(p::Parameter, given::UnivariateDistribution, name)
    _check_range(p, given, name)
    return ForEach(given, p.size)
end
# Numbers are fixed.
const _Elements = Union{
    AbstractArray{<:Distribution{Univariate}}, AbstractArray{<:Real},
}
function _several(p::Parameter, given::_Elements, name)
    _check_size(p, given, name)
    foreach(g -> _check_range(p, g, name), given)
    return given
end
function _several(p::Parameter, given::Distribution, name)
    _check_size(p, given, name)
    return given
end
_one(::Parameter, given, name) = throw(
    ArgumentError(
        "the prior for `$name` has to be a distribution, or a number to " *
            "hold it fixed"
    )
)
# Numbers among the priors of the coefficients hold those, and `nothing` is the
# default.
function _several(p::Parameter, given, name)
    name == "fixed" && _is_mixed(given) || _throw_several(p, name)
    _check_size(p, given, name)
    foreach(g -> g === nothing || _check_range(p, g, name), given)
    all(isnothing, given) && return ForEach(_default(p), p.size)
    return map(g -> something(g, _default(p)), given)
end
_is_mixed(given) = false
_is_mixed(given::AbstractVector) =
    all(g -> g isa Union{_Element, Nothing}, given)
_throw_several(p, name) = throw(
    ArgumentError(
        "the prior for `$name` has to be a distribution, an array of " *
            "$(_size_text(p.size)) distributions, or an array of " *
            "$(_size_text(p.size)) numbers to hold it fixed"
    )
)

_check_size(p, given, name) = size(given) == p.size || throw(
    DimensionMismatch(
        "the prior for `$name` has size $(_size_text(size(given))), and " *
            "needs $(_size_text(p.size))"
    )
)
function _check_range(p, given, name)
    lower, upper = _ends(given)
    lower >= p.lower && upper <= p.upper || throw(
        ArgumentError(
            "`$name` cannot go " * _range_text(p) * ", and its prior does. " *
                "Truncate it, as in " * _truncated_text(p)
        )
    )
    return nothing
end
_range_text(p) = isfinite(p.upper) ?
    "below $(_text(p.lower)) or above $(_text(p.upper))" :
    "below $(_text(p.lower))"
_truncated_text(p) = isfinite(p.upper) ?
    "`truncated(prior, $(_text(p.lower)), $(_text(p.upper)))`" :
    "`truncated(prior; lower = $(_text(p.lower)))`"
_text(x) = isinteger(x) ? string(Int(x)) : string(x)
_ends(x::Real) = (x, x)
_ends(d) = (minimum(d), maximum(d))

end
