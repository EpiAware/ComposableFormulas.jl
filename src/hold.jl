# == coefficients held at numbers ==

# The priors of the coefficients in their order, from those given by name.
# `nothing` stands for the default.
function _in_order(priors, terms::NamedTuple)
    priors isa NamedTuple && haskey(priors, :fixed) && haskey(terms, :fixed) ||
        return priors
    given = priors.fixed isa Pair ? [priors.fixed] : priors.fixed
    given isa AbstractVector || return priors
    is_pair = Bool[g isa Pair for g in given]
    any(is_pair) || return priors
    all(is_pair) || throw(
        ArgumentError(
            "the priors for `fixed` are either all given by name, as in " *
                "`[\"x\" => 0]`, or one for each coefficient"
        )
    )
    names = labels(terms.fixed)
    each = Any[nothing for _ in names]
    seen = Int[]
    for (name, prior) in given
        i = findfirst(isequal(string(name)), names)
        i === nothing && throw(
            ArgumentError(
                "there is a prior for the coefficient `$name`, and the " *
                    "formula has " * _list(names)
            )
        )
        i in seen && throw(
            ArgumentError("the coefficient `$name` has two priors")
        )
        push!(seen, i)
        each[i] = prior
    end
    return merge(priors, (; fixed = map(identity, each)))
end

# Which coefficients a fit estimates, if it holds some at numbers.
function _is_free(priors, n)
    given = priors isa NamedTuple ? get(priors, :fixed, nothing) : nothing
    given isa AbstractVector && length(given) == n || return fill(true, n)
    return Bool[!(g isa Real) for g in given]
end

# This stands in `held` for `fixed` when only some coefficients are held.
struct PartlyHeld{R}
    "The place of each coefficient among those estimated, plus one, or 1."
    at::Vector{Int}
    "The number of each one that is held, and 0 for the others."
    value::Vector{Float64}
    "How `qr` turns those that are estimated, or `nothing`."
    turned::R
end
function PartlyHeld(is_free::Vector{Bool}, given, turned)
    at = [f * i + 1 for (f, i) in zip(is_free, cumsum(is_free))]
    value = zeros(length(is_free))
    for i in eachindex(value)
        is_free[i] || (value[i] = given[i])
    end
    return PartlyHeld(at, value, turned)
end

function _read(::Shape{1}, held::PartlyHeld, x, i)
    n = count(>(1), held.at)
    return x[i:(i + n - 1)], i + n
end
_turn(held::PartlyHeld, x) =
    vcat(zero(eltype(x)), _turn(held.turned, x))[held.at] .+ held.value
_shift(held::PartlyHeld, fixed, x) = _shift(held.turned, fixed, x)

# What a fit works on for the fixed effects, if not on the coefficients.
function _change(held, term::Fixed, priors)
    held === nothing || return held
    n = length(labels(term))
    is_free = _is_free(priors, n)
    turned = term.rotation === nothing ? nothing :
        Rotated(term.rotation, count(is_free))
    return all(is_free) ? turned : PartlyHeld(is_free, priors.fixed, turned)
end
