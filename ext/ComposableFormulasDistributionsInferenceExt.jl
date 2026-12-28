@doc raw"""
Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasDistributionsInferenceExt

using ComposableFormulas: AroundIntercept, Effects, Parameter,
    _centred_logprior, _is_centred, _unflatten, priors
using Distributions: Distribution, UnivariateDistribution, mean, median,
    product_distribution
import DistributionsInference: estimated_rows, extra_logprior, parameter_rows,
    reconstruct_rows

parameter_rows(E::Effects) = _rows((), priors(E), E.info.parameters)

# The levels of a centred group have no prior of their own, and are estimated.
function estimated_rows(E::Effects)
    level = Symbol(E.info.centred, ".level")
    is_free = _is_centred(E) && E.held[E.info.centred].level === nothing
    return filter(parameter_rows(E)) do row
        row.prior !== nothing || is_free && row.name === level
    end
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
