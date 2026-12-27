@doc raw"""
Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasDistributionsInferenceExt

using ComposableFormulas: Effects, _unflatten, priors
using Distributions: Distribution, UnivariateDistribution, mean, median,
    product_distribution
import DistributionsInference: parameter_rows, reconstruct_rows

const _LINE = (-Inf, Inf)

function parameter_rows(E::Effects)
    return reduce(
        vcat, _rows(name, prior) for (name, prior) in pairs(priors(E))
    )
end

_rows(name, prior) = [_row(name, prior, _LINE)]
_rows(name, prior::NamedTuple) = [
    _row(Symbol(name, ".σ"), prior.σ, (0.0, Inf)),
    _row(Symbol(name, ".z"), prior.z, _LINE),
]
_row(name, prior::Distribution, support) =
    (; name, value = _centre(prior), prior, support)
_row(name, priors::AbstractVector{<:Distribution}, support) = (;
    name, value = map(_centre, priors), prior = product_distribution(priors),
    support,
)
_row(name, value, support) = (; name, value, prior = nothing, support)

_centre(prior::UnivariateDistribution) = median(prior)
_centre(prior) = mean(prior)

reconstruct_rows(E::Effects, x::AbstractVector) = E(_unflatten(E, x))

end
