@doc raw"""
Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasDistributionsInferenceExt

using ComposableFormulas: Effects, Shape, _shapes, _unflatten, priors
using Distributions: Distribution, UnivariateDistribution, mean, median,
    product_distribution
import DistributionsInference: parameter_rows, reconstruct_rows

function parameter_rows(E::Effects)
    return reduce(
        vcat, map(_rows, keys(E.parts), values(priors(E)), _all_shapes(E))
    )
end
_all_shapes(E) = map(_shapes, values(E.parts))

_rows(name, priors::NamedTuple, shapes::NamedTuple) = reduce(
    vcat, _rows(Symbol(name, ".", k), priors[k], shapes[k]) for k in keys(shapes)
)
function _rows(name, prior, s::Shape)
    support = (s.lower, s.upper)
    return [(; name, value = _centre(prior), prior = _joint(prior), support)]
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
