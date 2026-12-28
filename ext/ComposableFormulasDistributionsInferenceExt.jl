@doc raw"""
Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasDistributionsInferenceExt

using ComposableFormulas: AroundIntercept, Effects, Mixed, Parameter, Rotated,
    _centred_logprior, _is_centred, _turn_back, _unflatten, coefnames, priors
using Distributions: Distribution, Normal, UnivariateDistribution, insupport,
    logpdf, mean, median, product_distribution
using DistributionsInference: FlexiChains
using LinearAlgebra: logabsdet
import DistributionsInference: estimated_rows, extra_logprior,
    extra_prior_state, parameter_rows, reconstruct_rows,
    to_parameter_distribution, to_parameters

# A fit works on the parameters, other than for a group that is centred in part
# and the covariates of `qr`.
parameter_rows(E::Effects) =
    mapreduce(row -> _worked_on(E, row), vcat, _parameters(E))
_parameters(E) = _rows((), priors(E), E.info.parameters)

# A row with no prior of its own is estimated if `extra_logprior` has one.
function estimated_rows(E::Effects)
    free = _free(E)
    return filter(parameter_rows(E)) do row
        row.prior !== nothing || row.name in free
    end
end
function _free(E)
    level = _has_free_level(E) ? (_level_name(E, _centred_group(E)),) : ()
    return _is_rotated(E) ? (:fixed_rotated, level...) : level
end
function _has_free_level(E)
    group = _centred_group(E)
    return group !== nothing && !(E.held[group].level isa AbstractArray)
end
_level_name(E, group) =
    Symbol(group, _is_rotated(E) ? ".level_rotated" : ".level")
_centred_group(E) = _is_centred(E) ? _group_name(E.info.centred) : nothing
_group_name(group::Symbol) = group
_group_name(::NamedTuple{K}) where {K} = only(K)
_is_rotated(E) = haskey(E.held, :fixed) && E.held.fixed isa Rotated
_is_mixed(E) =
    _is_centred(E) && E.held[_centred_group(E)].level isa Mixed

function _worked_on(E, row)
    row.name === :fixed && _is_rotated(E) && return [_rotated(E, row)]
    group = _centred_group(E)
    row.name === Symbol(group, ".level") || return [row]
    held = E.held[group].level
    held isa AbstractArray && return [row]
    row = (; row..., name = _level_name(E, group))
    return held isa Mixed ? _split(held, group, row) : [row]
end

# The levels that are centred, and the `z` of the others.
function _split(mixed, group, row)
    n = count(==(1), mixed.centred)
    k = length(mixed.at) - n
    z = (;
        name = Symbol(group, ".z"), value = zeros(k),
        prior = product_distribution(fill(Normal(0, 1), k)),
        support = (-Inf, Inf),
    )
    return n == 0 ? [z] : [(; row..., value = zeros(n)), z]
end

# The prior stays on the coefficients, and `extra_logprior` adds it.
function _rotated(E, row)
    _check_no_limits(priors(E).fixed, coefnames(E).fixed)
    value = _turn_back(E.held.fixed, row.value)
    return (; row..., name = :fixed_rotated, value, prior = nothing)
end
function _check_no_limits(priors::AbstractArray, names)
    i = findfirst(d -> isfinite(minimum(d)) || isfinite(maximum(d)), priors)
    return i === nothing || _throw_limits(" for `$(names[i])`")
end
_check_no_limits(prior, names) =
    all(x -> insupport(prior, fill(x, length(names))), (-1.0e6, 1.0e6)) ||
    _throw_limits("")
_throw_limits(which) = throw(
    ArgumentError(
        "`qr` needs priors for `fixed` without limits, and the one$which has " *
            "some. Use one without, or leave out `qr`"
    )
)

# The prior of the coefficients, and what the change to `fixed_rotated` adds to
# the log density.
extra_prior_state(E::Effects) = _is_rotated(E) ? (;
        prior = _joint(priors(E).fixed),
        change = first(logabsdet(E.held.fixed.turn)),
    ) : nothing
function extra_logprior(E::Effects, values, x, state)
    state === nothing && !_is_centred(E) && return 0.0
    θ = _unflatten(E, x)
    return _centred_logprior(E, θ) + _fixed_logprior(state, θ)
end
_fixed_logprior(::Nothing, θ) = 0.0
_fixed_logprior((; prior, change), θ) = logpdf(prior, θ.fixed) + change

# The parameters, whatever the fit worked on.
function to_parameters(
        E::Effects, chain::FlexiChains.FlexiChain{Symbol}; kwargs...
    )
    raw = invoke(
        to_parameters, Tuple{Any, FlexiChains.FlexiChain}, E, chain; kwargs...
    )
    _is_mixed(E) || _is_rotated(E) || return raw
    draws = map(eachindex(first(raw))) do i
        x = reduce(vcat, vec(collect(draws[i])) for draws in raw)
        _by_name((), _unflatten(E, x))
    end
    level = _has_free_level(E) ? Symbol(_centred_group(E), ".level") : nothing
    names = [
        row.name for row in _parameters(E)
            if row.prior !== nothing || row.name === level
    ]
    return NamedTuple{Tuple(names)}(
        Tuple([draw[name] for draw in draws] for name in names)
    )
end
_by_name(name, x) = Dict{Symbol, Any}(Symbol(join(name, ".")) => x)
_by_name(name, θ::NamedTuple) =
    reduce(merge, _by_name((name..., k), θ[k]) for k in keys(θ))

# It fits a distribution to what a fit works on, and reads that from the
# parameters above.
function to_parameter_distribution(
        E::Effects, chain::FlexiChains.FlexiChain; kwargs...
    )
    option = _is_rotated(E) ? "`qr`" :
        _is_mixed(E) ? "a group that is centred in part" : nothing
    option === nothing || throw(
        ArgumentError(
            "`to_parameter_distribution` does not support $option. Leave it " *
                "out of `effects`"
        )
    )
    return invoke(
        to_parameter_distribution, Tuple{Any, FlexiChains.FlexiChain}, E,
        chain; kwargs...
    )
end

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
