# The prior or number of each parameter. `given` has what `uncertain` set, as a
# named tuple with the names of the parameters, and leaves out the rest. For an
# array it is one distribution, or an array with a distribution, a number or
# `nothing` for each element.

# The prior that a parameter has if nobody chose one, on the scale of the link.
_default(p::Parameter) = something(p.prior, _default_for_range(p))
function _default_for_range(p)
    (; lower, upper) = p
    isfinite(lower) && isfinite(upper) && return Uniform(lower, upper)
    isfinite(lower) || isfinite(upper) || return Normal(0, 1)
    return truncated(
        Normal(0, 0.5); lower = isfinite(lower) ? lower : nothing,
        upper = isfinite(upper) ? upper : nothing
    )
end
# The levels of a centred group have the prior `Normal(intercept, σ)`, which is
# not one distribution, so `nothing` stands for it.
_default(::Parameter{1, AroundIntercept}) = nothing

_prior_of(p, ::Nothing) = _default(p)
_prior_of(p, given) = given
_prior_of(p, given::AbstractArray) =
    _one_if_same(map(g -> something(g, _default(p)), given))
# A fit is faster with one prior than with several that are the same.
_one_if_same(each) = allequal(each) && !(first(each) isa Real) ?
    first(each) : map(identity, each)

# Which numbers a fit estimates.
_is_estimated(::Parameter{0}, prior) = !(prior isa Real)
_is_estimated(p::Parameter, prior) =
    prior isa AbstractArray ? map(x -> !(x isa Real), prior) :
    fill(true, p.size)

function _check_ranges(ps::NamedTuple, given::NamedTuple, path = "")
    for (k, x) in pairs(given)
        _check_ranges(ps[k], x, "$path$k.")
    end
    return nothing
end
_check_ranges(p::Parameter, ::Nothing, path) = nothing
_check_ranges(p::Parameter, given::AbstractArray, path) =
    foreach(x -> _check_ranges(p, x, path), given)
function _check_ranges(p::Parameter, given, path)
    _is_inside(p, given) && return nothing
    throw(
        ArgumentError(
            "`$(chop(path))` cannot go " * _range_text(p) * ", and its " *
                "prior does. Truncate it, as in " * _truncated_text(p)
        )
    )
end
_range_text(p) = isfinite(p.upper) ?
    "below $(_text(p.lower)) or above $(_text(p.upper))" :
    "below $(_text(p.lower))"
_truncated_text(p) = isfinite(p.upper) ?
    "`truncated(prior, $(_text(p.lower)), $(_text(p.upper)))`" :
    "`truncated(prior; lower = $(_text(p.lower)))`"
_text(x::Real) = isinteger(x) ? string(Int(x)) : string(x)
_is_inside(p, x::Real) = p.lower <= x <= p.upper
function _is_inside(p, prior)
    _is_whole(prior) || return minimum(prior) >= p.lower &&
        maximum(prior) <= p.upper
    # Not all of these say what their range is, so this moves one number at a
    # time out of the range, and asks if the prior allows it.
    middle = _middle_of_all(p, prior)
    outside = filter(isfinite, (p.lower - 1, p.upper + 1))
    return !any(Iterators.product(eachindex(middle), outside)) do (i, x)
        moved = copy(middle)
        moved[i] = x
        _allows(prior, moved)
    end
end
# A product of different distributions has no `insupport`.
_allows(prior, x) = applicable(insupport, prior, x) ? insupport(prior, x) :
    logpdf(prior, x) > -Inf
