@doc raw"""
Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasDistributionsInferenceExt

using ComposableFormulas: Effects, Parameter, _unflatten, priors
using Distributions: Distribution, UnivariateDistribution, mean, median,
    product_distribution
import DistributionsInference: parameter_rows, reconstruct_rows

parameter_rows(E::Effects) = _rows((), priors(E), E.parameters)

_rows(name, priors::NamedTuple, ps::NamedTuple) = reduce(
    vcat, _rows((name..., k), priors[k], ps[k]) for k in keys(ps)
)
function _rows(name, prior, p::Parameter)
    return [
        (;
            name = Symbol(join(name, ".")), value = _centre(prior),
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

reconstruct_rows(E::Effects, x::AbstractVector) = E(_unflatten(E, x))

end
