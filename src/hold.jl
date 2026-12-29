# == numbers that are held ==

# The numbers among the priors of the coefficients, and `nothing` for those that
# a fit estimates.
function _numbers(term::Coefficients, given)
    n = length(_slopes(term))
    coef = _given(given, :coef)
    slopes = coef isa AbstractVector && length(coef) == n ? coef :
        fill(nothing, n)
    each = _has_intercept(term) ? Any[_given(given, :intercept); slopes] :
        Any[slopes;]
    return Union{Float64, Nothing}[g isa Real ? g : nothing for g in each]
end
_is_free(term, given) = Bool[g === nothing for g in _numbers(term, given)]

# This stands in `held` for an array of which only some numbers are held.
struct PartlyHeld{R}
    "The place of each number among those estimated, plus one, or 1."
    at::Vector{Int}
    "The number of each one that is held, and 0 for the others."
    value::Vector{Float64}
    "How `qr` turns those that are estimated, or `nothing`."
    turned::R
end
function PartlyHeld(numbers, turned)
    is_free = numbers .=== nothing
    at = [f * i + 1 for (f, i) in zip(is_free, cumsum(is_free))]
    return PartlyHeld(at, Float64[something(x, 0) for x in numbers], turned)
end

function _read(::Shape{1}, held::PartlyHeld{Rotated}, x, i)
    n = count(>(1), held.at)
    return x[i:(i + n - 1)], i + n
end
# Nothing depends on what a fit works on, so these are the parameters.
function _read(p::Shape, held::PartlyHeld{Nothing}, x, i)
    n = count(>(1), held.at)
    return _in_shape(p, _fill_in(held, x[i:(i + n - 1)])), i + n
end
_in_shape(::Shape{1}, x) = x
_in_shape(p::Shape, x) = reshape(x, p.size)
_fill_in(held, x) = vcat(zero(eltype(x)), x)[held.at] .+ held.value
_turn(held::PartlyHeld, x) = _fill_in(held, _turn(held.turned, x))
_turn(held::PartlyHeld{Nothing}, x) = x
_shift(held::PartlyHeld, coef, x) = _shift(held.turned, coef, x)

# What a fit holds of the coefficients, or works on in their place.
function _hold_part(term::Coefficients, ps, given)
    numbers = _numbers(term, given)
    n = count(isnothing, numbers)
    n == 0 && return length(numbers) == 1 && _has_intercept(term) ?
        Held(Float64[numbers;]) : Float64[numbers;]
    turned = term.rotation === nothing ? nothing : Rotated(term.rotation, n)
    return n == length(numbers) ? turned : PartlyHeld(numbers, turned)
end
