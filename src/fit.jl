# What InferenceAdapters needs to fit a formula. `to_logdensity`, `to_wren` and
# `to_turing` take a predictor in place of a distribution, and the likelihood
# receives the number for each row.

# == the parameters as a user names them ==

# One row for each parameter, whatever a fit works on.
_public_rows(E) = _rows(
    (), E.info.parameters, E.info.priors, _meaning(E.info.terms)
)
_rows(path, ps::NamedTuple, given, labels) = reduce(
    vcat, _rows((path..., k), ps[k], _given(given, k), _labels_of(labels, k))
        for k in keys(ps)
)
_labels_of(labels, k) = labels
_labels_of(labels::NamedTuple, k) = get(labels, k, nothing)
function _rows(path, p::Parameter, given, labels)
    prior = _prior_of(p, given)
    return [
        (;
            name = Symbol(join(path, ".")), value = _start(p, prior), prior,
            support = (p.lower, p.upper),
            labels = p isa Parameter{0} ? nothing : labels,
            default = _is_whole(p.prior) ? given === nothing :
                _is_default(given),
            usual = _default(p), free = _is_estimated(p, prior),
            # The values have one prior between them.
            together = _is_whole(p.prior),
        ),
    ]
end
_is_default(given) = given === nothing
_is_default(given::AbstractArray) = map(isnothing, given)

# Where a fit starts.
_start(::Parameter{0}, prior) = _centre(prior)
_start(p::Parameter, prior) = prior isa AbstractArray ? map(_centre, prior) :
    _is_whole(prior) ? _middle_of_all(p, prior) :
    fill(_centre(prior), p.size)
# Some distributions have no mean.
function _middle_of_all(p, prior)
    middle = collect(float(mean(prior)))
    return all(isfinite, middle) ? middle :
        fill(_centre(_default_for_range(p)), p.size)
end
_centre(::Nothing) = 0.0
_centre(x::Real) = float(x)
# A flat prior has no median.
function _centre(prior::UnivariateDistribution)
    applicable(quantile, prior, 0.5) && return float(median(prior))
    lower, upper = minimum(prior), maximum(prior)
    isfinite(lower) && isfinite(upper) && return (lower + upper) / 2
    return isfinite(lower) ? lower + 1.0 : isfinite(upper) ? upper - 1.0 : 0.0
end

# What a user can set, and the rest as a fit has it.
function named_rows(E::Predictor)
    drawn = _drawn_names(E)
    rows = Any[]
    for row in _public_rows(E)
        row.name in drawn ? append!(rows, _worked_on(E, row)) : push!(rows, row)
    end
    return map(row -> Base.structdiff(row, (; free = nothing)), rows)
end
_drawn_names(E) =
    [Symbol(join(path, ".")) for path in _drawn_in(E.info.terms)]

function with_named_rows(E::Predictor, rows)
    drawn = _drawn_names(E)
    given = (;)
    for row in _public_rows(E)
        row.name in drawn && continue
        new = rows[findfirst(r -> r.name === row.name, rows)]
        all(new.default) && continue
        given = _put(given, _path_of(row), _chosen(new.prior, new.default))
    end
    return _with_priors(E, given)
end
# Without those that nobody chose.
_chosen(prior, default) = prior
_chosen(prior, default::AbstractArray) = [
    default[i] ? nothing : _each_of(prior, i) for i in CartesianIndices(default)
]
_each_of(prior, i) = prior
_each_of(prior::AbstractArray, i) = prior[i]
_path_of(row) = Tuple(Symbol.(split(string(row.name), ".")))
_put(given, (k,)::Tuple{Symbol}, x) = merge(given, NamedTuple{(k,)}((x,)))
function _put(given, path, x)
    k = first(path)
    inside = _put(get(given, k, (;)), Base.tail(path), x)
    return merge(given, NamedTuple{(k,)}((inside,)))
end

# == the parameters as a fit has them ==

# A fit works on the parameters, other than for a group that is centred in part
# and the covariates of `qr`.
function parameter_rows(E::Predictor)
    rows = _public_rows(E)
    _is_rotated(E) && (rows = _rotated(E, rows))
    return mapreduce(row -> _worked_on(E, row), vcat, rows)
end
# A row with no prior of its own is estimated if `extra_logprior` has one.
function estimated_rows(E::Predictor)
    free = _scored_together(E)
    return filter(parameter_rows(E)) do row
        row.prior !== nothing || row.name in free
    end
end
# A likelihood alone cannot place the effects of a group or the steps of a
# series. The coefficients can do without their priors.
function InferenceAdapters.model_priors(E::Predictor)
    drawn = _drawn_names(E)
    if _is_centred(E)
        group = _centred_group(E)
        push!(drawn, _level_name(E, group), Symbol(group, ".z"))
    end
    return Symbol[
        row.name for row in estimated_rows(E) if row.name in drawn
    ]
end
function _scored_together(E)
    level = _is_centred(E) ? (_level_name(E, _centred_group(E)),) : ()
    return _is_rotated(E) ? (:coef_rotated, level...) : level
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
_has_intercept(E::Predictor) = haskey(E.parameters, :intercept)
_is_mixed(E) =
    _is_centred(E) && E.held[_centred_group(E)].level isa Mixed

function _worked_on(E, row)
    group = _centred_group(E)
    row.name === Symbol(group, ".level") || return [_free_part(row)]
    row = (; row..., name = _level_name(E, group))
    held = E.held[group].level
    return held isa Mixed ? _split(held, group, row) : [row]
end

# Without the numbers that are held. A number is not estimated, so it has no
# prior here.
function _free_part(row)
    (; prior, free, value, labels) = row
    any(free) || return (; row..., prior = nothing)
    all(free) && return row
    return (;
        row..., value = value[free], prior = _one_if_same(prior[free]),
        labels = labels === nothing ? nothing : vec(collect(labels))[free],
    )
end

# The levels that are centred, and the `z` of the others.
function _split(mixed, group, row)
    centred = mixed.centred .== 1
    n = count(centred)
    z = (;
        row..., name = Symbol(group, ".z"),
        value = zeros(length(centred) - n), prior = Normal(0, 1),
        labels = row.labels[.!centred],
    )
    n == 0 && return [z]
    return [(; row..., value = zeros(n), labels = row.labels[centred]), z]
end

# For `qr`, one row in place of the intercept and slopes that are estimated. The
# prior of those stays on the coefficients, and `extra_logprior` adds it.
function _rotated(E, rows)
    coefs = filter(row -> row.name in (:intercept, :coef), rows)
    free = filter(row -> any(row.free), coefs)
    value = mapreduce(row -> _free_part(row).value, vcat, free)
    row = (;
        only(filter(row -> row.name === :coef, rows))..., name = :coef_rotated,
        value = _turn_back(_rotation(E), value), prior = nothing,
        labels = nothing, free = fill(true, length(value)),
    )
    return [row; filter(row -> !(row in free), rows)]
end

function _check_limits(E)
    names = coefnames(E).coef
    for row in _public_rows(E), i in eachindex(row.free)
        row.name in (:intercept, :coef) && row.free[i] || continue
        prior = _each_of(row.prior, i)
        isfinite(minimum(prior)) || isfinite(maximum(prior)) || continue
        name = row.name === :coef ? names[i] : "intercept"
        throw(
            ArgumentError(
                "`qr` needs priors for the coefficients without limits, and " *
                    "the one for `$name` has some. Use one without, or leave " *
                    "out `qr`"
            )
        )
    end
    return nothing
end

# The priors of the coefficients, which of them each is for, and what the change
# to `coef_rotated` adds to the log density.
function extra_prior_state(E::Predictor)
    _is_rotated(E) || return nothing
    _check_limits(E)
    rows = Dict(row.name => row for row in _public_rows(E))
    (; prior, free) = rows[:coef]
    return (;
        intercept = _has_intercept(E) && rows[:intercept].free ?
            rows[:intercept].prior : nothing,
        slopes = _by_type(_free_part(rows[:coef]).prior),
        # `nothing` for all of them, as reading the places takes time.
        at = all(free) ? nothing : _has_intercept(E) .+ findall(free),
        change = first(logabsdet(_rotation(E).turn)),
    )
end
function extra_logprior(E::Predictor, values, x, state)
    state === nothing && !_is_centred(E) && return 0.0
    θ = _unflatten(E, x)
    return _centred_logprior(E, θ) + _coef_logprior(E, state, θ)
end
_by_type(prior) = prior
# The slopes by the type of their prior, with a loop for each, as Enzyme cannot
# follow one loop over several types.
_by_type(priors::AbstractArray) = map(Tuple(unique(map(typeof, priors)))) do T
    at = findall(d -> d isa T, priors)
    return (T[priors[i] for i in at], at)
end
_coef_logprior(E, ::Nothing, θ) = 0.0
function _coef_logprior(E, (; intercept, slopes, at, change), θ)
    β = θ.coef
    s = _intercept_logpdf(intercept, β) + change
    at = at === nothing ? ((1 + _has_intercept(E)):length(β)) : at
    slopes isa Tuple && return _add_by_type(s, slopes, β, at)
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

reconstruct_rows(E::Predictor, x::AbstractVector) =
    _evaluate(E, _unflatten(E, x))

# == reading a fit ==

# The parameters, whatever the fit worked on.
function reported_parameters(E::Predictor, draws)
    rows = filter(row -> any(row.free), _public_rows(E))
    _is_mixed(E) || _is_rotated(E) || any(row -> !all(row.free), rows) ||
        return draws
    each = map(eachindex(first(draws))) do i
        x = reduce(vcat, vec(collect(values[i])) for values in draws)
        _by_name((), _to_public(E, _unflatten(E, x)))
    end
    names = [row.name for row in rows]
    return NamedTuple{Tuple(names)}(
        Tuple([draw[name] for draw in each] for name in names)
    )
end
_by_name(name, x) = Dict{Symbol, Any}(Symbol(join(name, ".")) => x)
_by_name(name, θ::NamedTuple) =
    reduce(merge, _by_name((name..., k), θ[k]) for k in keys(θ))

# With `qr` a fit works on numbers that other covariates would change.
function to_parameter_distribution(E::Predictor, chain; kwargs...)
    _is_rotated(E) && throw(
        ArgumentError(
            "`to_parameter_distribution` does not support `qr`, whose " *
                "numbers depend on the covariates of the first table. Fit " *
                "without it, to use the result as a prior"
        )
    )
    return invoke(
        to_parameter_distribution, Tuple{Any, Any}, E, chain; kwargs...
    )
end
