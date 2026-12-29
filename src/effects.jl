# How the effects were built. The values never need it.
struct Info
    formula::FormulaTerm
    rows::Int
    terms::NamedTuple
    parameters::NamedTuple
    priors::NamedTuple
    by::Any
    centred::Any
    separate::NamedTuple
    qr::Bool
end

@doc raw"""
The effects that [`effects`](@ref) builds from a formula and a table: a
function from parameters to one number for each row.

Call it as `R(θ)`, where `θ` is a named tuple with an entry for each part of
the formula:

- `fixed`, a vector with a number for each fixed effect.
- `place = (σ, z)` for a group `(1 | place)`, where `σ` is how much places
  differ and `z` has a number for each place.
  With `centred = :place` it is `place = (σ, level)`, where `level` is the
  intercept of each place.
- the name that the user gave a term of another package, with its parameters.

`coefnames(R)` says what each number in `fixed` and `z` is.

The fields are internal: `parts`, `offset`, `inverse`, `parameters`, `held`,
`arrangement` and `info`.

# Examples

```jldoctest
using ComposableFormulas: effects
using StatsModels

R = effects(@formula(log(R) ~ 1 + age), [(; age = :child), (; age = :adult)])
R((; fixed = [0.0, log(2)]))

# output

2-element Vector{Float64}:
 1.0
 2.0
```
"""
struct Effects{
        N, P <: Tuple, O <: Union{Nothing, Vector{Float64}}, F,
        Q <: NamedTuple{N}, H <: NamedTuple{N}, A,
    }
    "The numbers of each part of the formula."
    parts::NamedTuple{N, P}
    "The sum of the offsets in each row, or `nothing`."
    offset::O
    "The inverse of the link on the left side."
    inverse::F
    "The size of each parameter."
    parameters::Q
    "The parameters a fit holds fixed, with `nothing` for the others."
    held::H
    "Whether the numbers are given by row, as an array or as one number."
    arrangement::A
    "The formula, names, levels and priors the effects were built from."
    info::Info
end

# `table` is the one the user gave, as a single row gives a single number.
function _effects(
        terms, inverse, formula, table, priors, by, centred, separate, qr
    )
    single = _is_row(table)
    data = single ? _columns(formula, [table]) : _columns(formula, table; by)
    arrangement = single ? AsNumber() : _arrangement(by, data)
    ps = map(parameters, terms)
    _check_priors(priors, ps)
    return Effects(
        map(t -> at_rows(t, data), terms), _offsets(formula, data), inverse,
        map(_shape, ps), _hold_changed(_held(ps, priors), terms, priors),
        arrangement,
        Info(
            formula, length(first(data)), terms, ps, priors, by, centred,
            separate, qr
        )
    )
end

@inline function (E::Effects{N})(θ::NamedTuple) where {N}
    _has_names(θ, Val(N)) || _throw_parameters(E)
    given = values(NamedTuple{N}(θ))
    _check_all(values(E.parameters), given, N)
    each = map(row_effects, values(E.parts), given)
    η = foldl((a, b) -> Base.broadcasted(+, a, b), each)
    x = Base.materialize(Base.broadcasted(E.inverse, _add(η, E.offset)))
    return _arrange(E.arrangement, _in_rows(x, E.info.rows))
end
# An intercept alone gives one number, worked out once.
_in_rows(x, n) = x
_in_rows(x::Real, n) = fill(x, n)
_add(η, ::Nothing) = η
# Added at once, as Enzyme needs runtime activity for a constant array left in
# the broadcast.
_add(η, offset) = Base.materialize(η) .+ offset
(E::Effects)(θ) = _throw_parameters(E)

@noinline _throw_parameters(E::Effects) = throw(
    ArgumentError(
        "the parameters of this formula are " * _shape_text(E.parameters) *
            ", and `coefnames` names them"
    )
)

@doc raw"""
The names of the parameters of `E`, a named tuple with an entry for each part
of the formula.

For a group such as `(1 | place)` they are the values of `place`, in the order
of `place.z`.

# Arguments
- `E`: the effects, from [`effects`](@ref).

# Examples

```jldoctest
using ComposableFormulas: effects
using StatsModels

table = [(age = :child, place = :north), (age = :adult, place = :south)]
R = effects(@formula(log(R) ~ 1 + age + (1 | place)), table)
coefnames(R)

# output

(fixed = ["(Intercept)", "age: adult"], place = [:north, :south])
```
"""
StatsModels.coefnames(E::Effects) = map(labels, E.info.terms)
