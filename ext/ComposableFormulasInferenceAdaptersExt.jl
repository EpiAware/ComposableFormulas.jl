@doc raw"""
Lets InferenceAdapters.jl fit a formula: `to_logdensity`, `to_wren` and
`to_turing` take a predictor in place of a distribution, and the likelihood
receives the number for each row.
"""
module ComposableFormulasInferenceAdaptersExt

using ComposableFormulas: AroundIntercept, ForEach, Mixed, Parameter,
    PartlyHeld, Predictor, Rotated, _centred_logprior, _drawn_in, _evaluate,
    _filled, _is_centred, _meaning, _priors_given, _to_public,
    _turn_back, _unflatten, coefnames
using Distributions: Distribution, Normal, UnivariateDistribution, insupport,
    logpdf, mean, median
using LinearAlgebra: logabsdet
import InferenceAdapters: estimated_rows, extra_logprior,
    extra_prior_state, model_priors, parameter_rows, reconstruct_rows,
    reported_parameters, to_parameter_distribution

# A fit works on the parameters, other than for a group that is centred in part
# and the covariates of `qr`.
function parameter_rows(E::Predictor)
    rows = _parameters(E)
    _is_rotated(E) && (rows = _rotated(E, rows))
    return mapreduce(row -> _worked_on(E, row), vcat, rows)
end
_parameters(E) = _rows(
    (), _priors_given(E), E.info.parameters, _meaning(E.info.terms)
)

# A row with no prior of its own is estimated if `extra_logprior` has one.
function estimated_rows(E::Predictor)
    free = _free(E)
    return filter(parameter_rows(E)) do row
        row.prior !== nothing || row.name in free
    end
end
# A likelihood alone cannot place the effects of a group or the steps of a
# series. The coefficients can do without their priors.
function model_priors(E::Predictor)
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
    return _is_rotated(E) ? (:coef_rotated, level...) : level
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
_rotation(E) = haskey(E.held, :coef) ? _rotation_in(E.held.coef) : nothing
_rotation_in(held) = nothing
_rotation_in(held::Rotated) = held
_rotation_in(held::PartlyHeld) = held.turned
_is_rotated(E) = _rotation(E) !== nothing
_has_average(E) = _is_rotated(E) && _rotation(E).has_average
# Whether some slopes are held and others are not.
function _is_partly_held(E)
    haskey(E.held, :coef) && E.held.coef isa PartlyHeld || return false
    return _is_mix(_is_free_slope(E))
end
_is_mix(is_free) = any(is_free) && !all(is_free)
# Of the slopes, those that a fit estimates.
_is_free_slope(E) = _is_free_slope(E.held.coef, E)
_is_free_slope(held, E) = fill(true, length(coefnames(E).coef))
_is_free_slope(held::PartlyHeld, E) =
    held.at[(1 + _has_intercept(E)):end] .> 1
_has_intercept(E) = haskey(E.parameters, :intercept)
_is_mixed(E) =
    _is_centred(E) && E.held[_centred_group(E)].level isa Mixed

function _worked_on(E, row)
    row.name === :coef && _is_partly_held(E) && return [_estimated(E, row)]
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

# The slopes that are estimated, where others are held.
function _estimated(E, row)
    is_free = _is_free_slope(E)
    given = _estimated_priors(E, is_free)
    return (;
        row..., name = :coef_estimated, value = _centre(given),
        prior = _joint(given), labels = row.labels[is_free],
    )
end
# If the others were all left to the default, it is one prior for them all.
function _estimated_priors(E, is_free)
    given = _priors_given(E).coef
    all(is_free) && return given
    each = map(identity, _filled(given)[is_free])
    is_default = all(g -> g isa Union{Nothing, Real}, E.info.priors.coef)
    return is_default ? ForEach(first(each), size(each)) : each
end

# For `qr`, one row in place of the intercept and slopes that are estimated. The
# prior of those stays on the coefficients, and `extra_logprior` adds it.
function _rotated(E, rows)
    given = _estimated_priors(E, _is_free_slope(E))
    _check_no_limits(given, coefnames(E).coef[_is_free_slope(E)])
    value = _centre(given)
    if _estimates_intercept(E)
        prior = _priors_given(E).intercept
        _check_no_limits(ForEach(prior, (1,)), ["intercept"])
        value = [_centre(prior); value]
    end
    row = (;
        name = :coef_rotated, value = _turn_back(_rotation(E), value),
        prior = nothing, support = (-Inf, Inf), labels = nothing,
    )
    own = (:coef, (_estimates_intercept(E) ? (:intercept,) : ())...)
    return [row; filter(r -> !(r.name in own), rows)]
end
_estimates_intercept(E) =
    _has_intercept(E) && _priors_given(E).intercept isa Distribution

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
        "`qr` needs priors for `coef` without limits, and the one$which has " *
            "some. Use one without, or leave out `qr`"
    )
)

# The priors of the coefficients, which of them each is for, and what the change
# to `coef_rotated` adds to the log density.
function extra_prior_state(E::Predictor)
    _is_rotated(E) || return nothing
    is_free = _is_free_slope(E)
    return (;
        intercept = _estimates_intercept(E) ? _priors_given(E).intercept :
            nothing,
        slopes = _as_one(_joint(_estimated_priors(E, is_free))),
        # `nothing` for all of them, as reading the places takes time.
        at = all(is_free) ? nothing :
            _has_intercept(E) .+ findall(is_free),
        change = first(logabsdet(_rotation(E).turn)),
    )
end
function extra_logprior(E::Predictor, values, x, state)
    state === nothing && !_is_centred(E) && return 0.0
    θ = _unflatten(E, x)
    return _centred_logprior(E, θ) + _coef_logprior(E, state, θ)
end
_as_one(prior) = prior
# The slopes by the type of their prior, with a loop for each, as Enzyme cannot
# follow one loop over several types.
_as_one(priors::AbstractArray) = map(Tuple(unique(map(typeof, priors)))) do T
    at = findall(d -> d isa T, priors)
    return (T[priors[i] for i in at], at)
end
_coef_logprior(E, ::Nothing, θ) = 0.0
function _coef_logprior(E, (; intercept, slopes, at, change), θ)
    β = θ.coef
    s = _intercept_logpdf(intercept, β) + change
    at = at === nothing ? ((1 + _has_intercept(E)):length(β)) : at
    slopes isa Tuple && return _add_by_type(s, slopes, β, at)
    slopes isa UnivariateDistribution || return s + logpdf(slopes, β[at])
    # One running sum in this function, as Enzyme is slower with a call to
    # another for each prior.
    for i in at
        s += logpdf(slopes, β[i])
    end
    return s
end
_add_by_type(s, ::Tuple{}, β, at) = s
function _add_by_type(s, groups::Tuple, β, at)
    priors, which = first(groups)
    for k in eachindex(priors, which)
        s += logpdf(priors[k], β[at[which[k]]])
    end
    return _add_by_type(s, Base.tail(groups), β, at)
end
_intercept_logpdf(::Nothing, β) = zero(eltype(β))
_intercept_logpdf(prior, β) = logpdf(prior, first(β))

# The parameters, whatever the fit worked on.
function reported_parameters(E::Predictor, draws)
    _is_mixed(E) || _is_rotated(E) || _is_partly_held(E) || return draws
    each = map(eachindex(first(draws))) do i
        x = reduce(vcat, vec(collect(values[i])) for values in draws)
        _by_name((), _to_public(E, _unflatten(E, x)))
    end
    level = _has_free_level(E) ? Symbol(_centred_group(E), ".level") : nothing
    names = [
        row.name for row in _parameters(E)
            if row.prior !== nothing || row.name === level ||
            row.name === :coef && _is_partly_held(E)
    ]
    return NamedTuple{Tuple(names)}(
        Tuple([draw[name] for draw in each] for name in names)
    )
end
_by_name(name, x) = Dict{Symbol, Any}(Symbol(join(name, ".")) => x)
_by_name(name, θ::NamedTuple) =
    reduce(merge, _by_name((name..., k), θ[k]) for k in keys(θ))

# With `qr` a fit works on numbers that mean something else for other covariates.
function to_parameter_distribution(E::Predictor, chain; kwargs...)
    _is_rotated(E) && throw(
        ArgumentError(
            "`to_parameter_distribution` does not support `qr`, whose numbers " *
                "depend on the covariates of the first table. Fit without it, " *
                "to use the result as a prior"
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
# One for each number, whatever their types.
_joint(priors::AbstractArray{<:Distribution}) = priors
_joint(value) = nothing
_centre(prior::UnivariateDistribution) = median(prior)
_centre(each::ForEach) = fill(median(each.prior), each.size)
_centre(prior::Distribution) = mean(prior)
_centre(priors::AbstractArray{<:Distribution}) = map(_centre, priors)
_centre(value) = value
_value(prior, p) = _centre(prior)
_value(::Nothing, p::Parameter{1, AroundIntercept}) = zeros(p.size)

reconstruct_rows(E::Predictor, x::AbstractVector) =
    _evaluate(E, _unflatten(E, x))

end
