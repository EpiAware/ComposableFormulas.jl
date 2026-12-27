# How the effects were built. The values never need it.
struct Info
    formula::FormulaTerm
    rows::Int
    readers::NamedTuple
    priors::NamedTuple
end

@doc raw"""
The effects that [`effects`](@ref) builds from a formula and a table: a
function from parameters to one number for each row.

`coefnames(R)` names the parameters.
It holds the `parts` of the formula as numbers, the `inverse` of the link, the
parameters `held` fixed in a fit, and in `info` the formula, names and priors
it was built from.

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
struct Effects{N, P <: Tuple, F, H <: NamedTuple{N}}
    "The numbers of each part of the formula."
    parts::NamedTuple{N, P}
    "The inverse of the link on the left side."
    inverse::F
    "The parameters a fit holds fixed, with `nothing` for the others."
    held::H
    "The formula, names, levels and priors the effects were built from."
    info::Info
end

function _effects(readers, inverse, formula, data, priors)
    parts = map(p -> _numbers(p, data), readers)
    shapes = map(_shapes, parts)
    _check_priors(priors, shapes)
    held = NamedTuple(
        name => _held(s, get(priors, name, nothing))
            for (name, s) in pairs(shapes)
    )
    info = Info(formula, length(first(data)), readers, priors)
    return Effects(parts, inverse, held, info)
end

@inline function (E::Effects{N})(θ::NamedTuple) where {N}
    _has_names(θ, Val(N)) || _throw_parameters(E)
    parts, given = values(E.parts), values(θ[N])
    map((p, x, name) -> _check(_shapes(p), x, name), parts, given, N)
    η = foldl(
        (a, b) -> Base.broadcasted(+, a, b), map(_values, parts, given)
    )
    return Base.materialize(Base.broadcasted(E.inverse, η))
end
(E::Effects)(θ) = _throw_parameters(E)

@noinline function _throw_parameters(E::Effects)
    throw(
        ArgumentError(
            "the parameters of this formula are " *
                _shape_text(map(_shapes, E.parts)) *
                ", and `coefnames` names them"
        )
    )
end

@doc raw"""
The names of the parameters of `E`, a named tuple with an entry for each part
of the formula.

For a group such as `(1 | place)` they are the values of `place`, in the order
of `place.z`.
For a series such as `rw(week, age)` they are its steps and its groups.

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
