# How the effects were built. The values never need it.
struct Info
    formula::FormulaTerm
    rows::Int
    readers::NamedTuple
    priors::NamedTuple
    by::Any
end

@doc raw"""
The effects that [`effects`](@ref) builds from a formula and a table: a
function from parameters to one number for each row.

`coefnames(R)` names the parameters.
It holds the `parts` of the formula as numbers, the `inverse` of the link, the
parameters `held` fixed in a fit, the `arrangement` of the numbers, and in
`info` the formula, names and priors it was built from.

# Examples

```jldoctest
using ComposableFormulas, StatsModels

R = effects(@formula(log(R) ~ 1 + age), [(; age = :child), (; age = :adult)])
R((; fixed = [0.0, log(2)]))

# output

2-element Vector{Float64}:
 1.0
 2.0
```
"""
struct Effects{N, P <: Tuple, F, H <: NamedTuple{N}, A}
    "The numbers of each part of the formula."
    parts::NamedTuple{N, P}
    "The inverse of the link on the left side."
    inverse::F
    "The parameters a fit holds fixed, with `nothing` for the others."
    held::H
    "Whether the numbers are given by row, as an array or as one number."
    arrangement::A
    "The formula, names, levels and priors the effects were built from."
    info::Info
end

# `table` is the one the user gave, as a single row gives a single number.
function _effects(readers, inverse, formula, table, priors, by)
    single = _is_row(table)
    data = single ? _columns(formula, [table]) : _columns(formula, table; by)
    arrangement = single ? AsNumber() : _arrangement(by, data)
    parts = map(p -> _numbers(p, data), readers)
    held = NamedTuple(
        name => _held(p, get(priors, name, nothing))
            for (name, p) in pairs(readers)
    )
    info = Info(formula, length(first(data)), readers, priors, by)
    return Effects(parts, inverse, held, arrangement, info)
end

@inline function (E::Effects{N})(θ::NamedTuple) where {N}
    _check_parameters(E, θ)
    parts = map(_values, values(E.parts), values(NamedTuple{N}(θ)), N)
    η = foldl((a, b) -> Base.broadcasted(+, a, b), parts)
    x = Base.materialize(Base.broadcasted(E.inverse, η))
    return _arrange(E.arrangement, x)
end
(E::Effects)(θ) = _throw_parameters(E)

function _check_parameters(E::Effects{N}, ::NamedTuple{K}) where {N, K}
    length(N) == length(K) && all(in(K), N) || _throw_parameters(E)
    return nothing
end

@noinline function _throw_parameters(E::Effects)
    shapes = (_shape(name, part) for (name, part) in pairs(E.parts))
    throw(
        ArgumentError(
            "the parameters of this formula are (; " * join(shapes, ", ") *
                "), and `coefnames` names them"
        )
    )
end
_shape(name, p::FixedNumbers) = "$name = [$(_count(size(p.X, 2)))]"
_shape(name, p::GroupNumbers) = "$name = (σ = 1 number, z = [$(_count(p.n))])"
_count(n) = n == 1 ? "1 number" : "$n numbers"

@doc raw"""
The names of the parameters of `E`, a named tuple with an entry for each part
of the formula.

For a group such as `(1 | place)` they are the values of `place`, in the order
of `place.z`.

# Arguments
- `E`: the effects, from [`effects`](@ref).

# Examples

```jldoctest
using ComposableFormulas, StatsModels

table = [(age = :child, place = :north), (age = :adult, place = :south)]
R = effects(@formula(log(R) ~ 1 + age + (1 | place)), table)
coefnames(R)

# output

(fixed = ["(Intercept)", "age: adult"], place = [:north, :south])
```
"""
StatsModels.coefnames(E::Effects) = map(_names, E.info.readers)
