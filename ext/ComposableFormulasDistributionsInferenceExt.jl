@doc raw"""
Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasDistributionsInferenceExt

using ComposableFormulas: AroundIntercept, Effects, Mixed, Parameter,
    _centred_logprior, _is_centred, _unflatten, priors
using Distributions: Distribution, Normal, UnivariateDistribution, mean,
    median, product_distribution
using DistributionsInference: FlexiChains
import DistributionsInference: estimated_rows, extra_logprior, parameter_rows,
    reconstruct_rows, to_parameter_distribution, to_parameters

function parameter_rows(E::Effects)
    rows = _rows((), priors(E), E.info.parameters)
    return mapreduce(row -> _split(E, row), vcat, rows)
end

# The levels of a centred group have no prior of their own, and are estimated.
function estimated_rows(E::Effects)
    group = _centred_group(E)
    is_free = group !== nothing && !(E.held[group].level isa AbstractArray)
    level = Symbol(group, ".level")
    return filter(parameter_rows(E)) do row
        row.prior !== nothing || is_free && row.name === level
    end
end
_centred_group(E) = _is_centred(E) ? _group_name(E.info.centred) : nothing
_group_name(group::Symbol) = group
_group_name(::NamedTuple{K}) where {K} = only(K)

# A group that is centred in part has a row for the levels that are, and one for
# the `z` of the others.
function _split(E, row)
    group = _centred_group(E)
    row.name === Symbol(group, ".level") || return [row]
    mixed = E.held[group].level
    mixed isa Mixed || return [row]
    n = count(==(1), mixed.centred)
    k = length(mixed.at) - n
    z = (;
        name = Symbol(group, ".z"), value = zeros(k),
        prior = product_distribution(fill(Normal(0, 1), k)),
        support = (-Inf, Inf),
    )
    return n == 0 ? [z] : [(; row..., value = zeros(n)), z]
end

_is_mixed(E) =
    _is_centred(E) && E.held[_centred_group(E)].level isa Mixed

# Every level, whichever of them the fit was centred on.
function to_parameters(
        E::Effects, chain::FlexiChains.FlexiChain{Symbol}; kwargs...
    )
    raw = invoke(
        to_parameters, Tuple{Any, FlexiChains.FlexiChain}, E, chain; kwargs...
    )
    _is_mixed(E) || return raw
    group = _centred_group(E)
    level, z = Symbol(group, ".level"), Symbol(group, ".z")
    levels = map(eachindex(first(raw))) do i
        x = reduce(vcat, vec(collect(draws[i])) for draws in raw)
        _unflatten(E, x)[group].level
    end
    names = unique(k === z ? level : k for k in keys(raw))
    return NamedTuple{Tuple(names)}(
        Tuple(k === level ? levels : raw[k] for k in names)
    )
end
# It fits a distribution to what a fit works on, and reads that from the
# parameters above.
function to_parameter_distribution(
        E::Effects, chain::FlexiChains.FlexiChain; kwargs...
    )
    _is_mixed(E) && throw(
        ArgumentError(
            "`to_parameter_distribution` does not support a group that is " *
                "centred in part. Use `centred = :$(_centred_group(E))`"
        )
    )
    return invoke(
        to_parameter_distribution, Tuple{Any, FlexiChains.FlexiChain}, E,
        chain; kwargs...
    )
end
extra_logprior(E::Effects, values, x, state) =
    _is_centred(E) ? _centred_logprior(E, _unflatten(E, x)) : 0.0

_rows(name, priors::NamedTuple, ps::NamedTuple) = reduce(
    vcat, _rows((name..., k), priors[k], ps[k]) for k in keys(ps)
)
function _rows(name, prior, p::Parameter)
    return [
        (;
            name = Symbol(join(name, ".")), value = _value(prior, p),
            prior = _joint(prior), support = (p.lower, p.upper),
        ),
    ]
end

# A number is fixed, so it has no prior.
_joint(prior::Distribution) = prior
_joint(priors::AbstractArray{<:Distribution}) = product_distribution(priors)
_joint(value) = nothing
_centre(prior::UnivariateDistribution) = median(prior)
_centre(prior::Distribution) = mean(prior)
_centre(priors::AbstractArray{<:Distribution}) = map(_centre, priors)
_centre(value) = value
_value(prior, p) = _centre(prior)
_value(::Nothing, p::Parameter{1, AroundIntercept}) = zeros(p.size)

reconstruct_rows(E::Effects, x::AbstractVector) = E(_unflatten(E, x))

end
