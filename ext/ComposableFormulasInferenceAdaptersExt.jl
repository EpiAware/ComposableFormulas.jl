@doc raw"""
Lets InferenceAdapters.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take effects in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasInferenceAdaptersExt

using ComposableFormulas: AroundIntercept, Effects, ForEach, Mixed, Parameter,
    PartlyHeld, Rotated, _centred_logprior, _drawn_in, _filled, _is_centred,
    _meaning, _priors_given, _turn_back, _unflatten, coefnames
using Distributions: Distribution, Normal, UnivariateDistribution, insupport,
    logpdf, mean, median, product_distribution
using LinearAlgebra: logabsdet
import InferenceAdapters: estimated_rows, extra_logprior,
    extra_prior_state, model_priors, parameter_rows, reconstruct_rows,
    reported_parameters, to_parameter_distribution

# A fit works on the parameters, other than for a group that is centred in part
# and the covariates of `qr`.
parameter_rows(E::Effects) =
    mapreduce(row -> _worked_on(E, row), vcat, _parameters(E))
_parameters(E) = _rows(
    (), _priors_given(E), E.info.parameters, _meaning(E.info.terms)
)

# A row with no prior of its own is estimated if `extra_logprior` has one.
function estimated_rows(E::Effects)
    free = _free(E)
    return filter(parameter_rows(E)) do row
        row.prior !== nothing || row.name in free
    end
end
# A likelihood alone cannot place the effects of a group or the steps of a
# series. The coefficients can do without their priors.
function model_priors(E::Effects)
    drawn = [Symbol(join(path, ".")) for path in _drawn_in(E.info.terms)]
    if _has_free_level(E)
        group = _centred_group(E)
        push!(drawn, _level_name(E, group), Symbol(group, ".z"))
    end
    return Symbol[
        row.name for row in estimated_rows(E) if row.name in drawn
    ]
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
    Symbol(group, _has_average(E) ? ".level_rotated" : ".level")
_centred_group(E) = _is_centred(E) ? _group_name(E.info.centred) : nothing
_group_name(group::Symbol) = group
_group_name(::NamedTuple{K}) where {K} = only(K)
_rotation(E) = haskey(E.held, :fixed) ? _rotation_in(E.held.fixed) : nothing
_rotation_in(held) = nothing
_rotation_in(held::Rotated) = held
_rotation_in(held::PartlyHeld) = held.turned
_is_rotated(E) = _rotation(E) !== nothing
_has_average(E) = _is_rotated(E) && _rotation(E).has_average
_is_partly_held(E) = haskey(E.held, :fixed) && E.held.fixed isa PartlyHeld
_is_mixed(E) =
    _is_centred(E) && E.held[_centred_group(E)].level isa Mixed

function _worked_on(E, row)
    row.name === :fixed && return [_worked_on(E, row, E.held.fixed)]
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
        prior = Normal(0, 1), support = (-Inf, Inf),
        labels = row.labels[mixed.centred .== 0],
    )
    n == 0 && return [z]
    labels = row.labels[mixed.centred .== 1]
    return [(; row..., value = zeros(n), labels), z]
end

# For `fixed`, the coefficients that are estimated, and turned for `qr`. The
# prior of those stays on the coefficients, and `extra_logprior` adds it.
_worked_on(E, row, held) = row
function _worked_on(E, row, held::Union{PartlyHeld, Rotated})
    given, names = _estimated_priors(E, held), coefnames(E).fixed
    value = _centre(given)
    _is_rotated(E) || return (;
        row..., name = :fixed_estimated, value, prior = _joint(given),
        labels = _estimated(held, row.labels),
    )
    _check_no_limits(given, _estimated(held, names))
    value = _turn_back(_rotation(E), value)
    return (;
        row..., name = :fixed_rotated, value, prior = nothing, labels = nothing,
    )
end
# If the others were all left to the default, it is one prior for them all.
_estimated_priors(E, held) = _priors_given(E).fixed
function _estimated_priors(E, held::PartlyHeld)
    each = _estimated(held, _filled(_priors_given(E).fixed))
    is_default = all(g -> g isa Union{Nothing, Real}, E.info.priors.fixed)
    return is_default ? ForEach(first(each), size(each)) : each
end
_estimated(held, x) = x
_estimated(held::PartlyHeld, x) = map(identity, x[held.at .> 1])
function _check_no_limits(priors::AbstractArray, names)
    i = findfirst(d -> isfinite(minimum(d)) || isfinite(maximum(d)), priors)
    return i === nothing || _throw_limits(" for `$(names[i])`")
end
_check_no_limits(each::ForEach, names) = _check_no_limits(_filled(each), names)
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
        prior = _joint(_estimated_priors(E, E.held.fixed)),
        change = first(logabsdet(_rotation(E).turn)),
    ) : nothing
function extra_logprior(E::Effects, values, x, state)
    state === nothing && !_is_centred(E) && return 0.0
    θ = _unflatten(E, x)
    return _centred_logprior(E, θ) + _fixed_logprior(state, E.held.fixed, θ)
end
_fixed_logprior(::Nothing, held, θ) = 0.0
_fixed_logprior((; prior, change), held, θ) =
    _sum_logpdf(prior, _estimated(held, θ.fixed)) + change
_sum_logpdf(prior, β) = logpdf(prior, β)
_sum_logpdf(prior::UnivariateDistribution, β) = sum(b -> logpdf(prior, b), β)

# The parameters, whatever the fit worked on.
function reported_parameters(E::Effects, draws)
    _is_mixed(E) || _is_rotated(E) || _is_partly_held(E) || return draws
    each = map(eachindex(first(draws))) do i
        x = reduce(vcat, vec(collect(values[i])) for values in draws)
        _by_name((), _unflatten(E, x))
    end
    level = _has_free_level(E) ? Symbol(_centred_group(E), ".level") : nothing
    names = [
        row.name for row in _parameters(E)
            if row.prior !== nothing || row.name === level ||
            row.name === :fixed && _is_partly_held(E)
    ]
    return NamedTuple{Tuple(names)}(
        Tuple([draw[name] for draw in each] for name in names)
    )
end
_by_name(name, x) = Dict{Symbol, Any}(Symbol(join(name, ".")) => x)
_by_name(name, θ::NamedTuple) =
    reduce(merge, _by_name((name..., k), θ[k]) for k in keys(θ))

# The law of a fit is over what the fit worked on. With these there are numbers
# without a prior of their own, which `with_priors` could not replace.
function to_parameter_distribution(E::Effects, chain; kwargs...)
    option = _is_rotated(E) ? "`qr`" :
        _is_mixed(E) ? "a group that is centred in part" : nothing
    option === nothing || throw(
        ArgumentError(
            "`to_parameter_distribution` does not support $option. Fit " *
                "without it, to use the result as a prior"
        )
    )
    return invoke(
        to_parameter_distribution, Tuple{Any, Any}, E, chain; kwargs...
    )
end

_rows(name, priors::NamedTuple, ps::NamedTuple, labels) = reduce(
    vcat, _rows((name..., k), priors[k], ps[k], _labels_of(labels, k))
        for k in keys(ps)
)
_labels_of(labels, k) = labels
_labels_of(labels::NamedTuple, k) = get(labels, k, nothing)
function _rows(name, prior, p::Parameter, labels)
    return [
        (;
            name = Symbol(join(name, ".")), value = _value(prior, p),
            prior = _joint(prior), support = (p.lower, p.upper),
            labels = p isa Parameter{0} ? nothing : labels,
        ),
    ]
end

# A number is fixed, so it has no prior.
_joint(prior::Distribution) = prior
_joint(each::ForEach) = each.prior
_joint(priors::AbstractArray{<:Distribution}) = product_distribution(priors)
_joint(value) = nothing
_centre(prior::UnivariateDistribution) = median(prior)
_centre(each::ForEach) = fill(median(each.prior), each.size)
_centre(prior::Distribution) = mean(prior)
_centre(priors::AbstractArray{<:Distribution}) = map(_centre, priors)
_centre(value) = value
_value(prior, p) = _centre(prior)
_value(::Nothing, p::Parameter{1, AroundIntercept}) = zeros(p.size)

reconstruct_rows(E::Effects, x::AbstractVector) = E(_unflatten(E, x))

end
