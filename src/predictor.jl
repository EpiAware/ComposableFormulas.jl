# How the predictor was built. The values never need it.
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
What [`predictor`](@ref) builds from a formula and a table: a function from
parameters to one number for each row.

Call it as `R(θ)`, where `θ` is a named tuple with an entry for each part of
the formula:

- `intercept`, one number, unless the formula has `0 +`.
- `coef`, a vector with a number for each other coefficient, if it has any.
- `place = (σ, z)` for a group `(1 | place)`, where `σ` is how much places
  differ and `z` has a number for each place.
  With `centred = :place` it is `place = (σ, level)`, where `level` is the
  intercept of each place.
- the name that the user gave a term of another package, with its parameters.

`coefnames(R)` says what each number in `coef` and `z` is.

The fields are internal: `parts`, `offset`, `inverse`, `parameters`, `held`,
`arrangement` and `info`.

# Examples

```jldoctest
using ComposableFormulas: predictor
using StatsModels

R = predictor(@formula(log(R) ~ 1 + age), [(; age = :child), (; age = :adult)])
R((intercept = 0.0, coef = [log(2)]))

# output

2-element Vector{Float64}:
 1.0
 2.0
```
"""
struct Predictor{
        N, P <: Tuple, O <: Union{Nothing, Vector{Float64}}, F,
        Q <: NamedTuple, H <: NamedTuple{N}, A,
    }
    "The numbers of each part of the formula, with one for all coefficients."
    parts::NamedTuple{N, P}
    "The sum of the offsets in each row, or `nothing`."
    offset::O
    "The inverse of the link on the left side."
    inverse::F
    "The size of each parameter."
    parameters::Q
    "The parameters a fit holds fixed, with `nothing` for the others, by part."
    held::H
    "Whether the numbers are given by row, as an array or as one number."
    arrangement::A
    "The formula, names, levels and priors it was built from."
    info::Info
end

# `table` is the one the user gave, as a single row gives a single number.
function _predictor(
        terms, inverse, formula, table, priors, by, centred, separate, qr;
        processed = nothing
    )
    single = _is_row(table)
    data = single ? _columns(formula, [table]) : _columns(formula, table; by)
    arrangement = single ? AsNumber() : _arrangement(by, data)
    ps = _parameters_of(terms)
    return Predictor(
        map(t -> _at_rows(t, data, processed), terms),
        _offsets(formula, data), inverse,
        map(_shape, ps), _hold(terms, ps, priors),
        arrangement,
        Info(
            formula, length(first(data)), terms, ps, priors, by, centred,
            separate, qr
        )
    )
end

# The same predictor with other priors. The numbers of its rows stay.
function _with_priors(E::Predictor, priors)
    (; formula, rows, terms, parameters, by, centred, separate, qr) = E.info
    _check_ranges(parameters, priors)
    qr && (terms = _rotate(terms, priors))
    return Predictor(
        E.parts, E.offset, E.inverse, E.parameters,
        _hold(terms, parameters, priors), E.arrangement,
        Info(
            formula, rows, terms, parameters, priors, by, centred, separate, qr
        )
    )
end

@inline function (E::Predictor)(θ::NamedTuple)
    ps = E.parameters
    _has_names(θ, Val(keys(ps))) || _throw_parameters(E)
    given = NamedTuple{keys(ps)}(θ)
    _check_all(values(ps), values(given), keys(ps))
    return _evaluate(E, _join(E, given))
end
# With the parameters by part, as `_join` gives them.
@inline function _evaluate(E, θ)
    each = map(row_effects, values(E.parts), values(θ))
    η = foldl((a, b) -> Base.broadcasted(+, a, b), each)
    x = Base.materialize(Base.broadcasted(E.inverse, _add(η, E.offset)))
    return _arrange(E.arrangement, _in_rows(x, E.info.rows))
end
# An intercept alone gives one number, worked out once.
_in_rows(x, n) = x
_in_rows(x::Number, n) = fill(x, n)
_add(η, ::Nothing) = η
# Added at once, as Enzyme needs runtime activity for a constant array left in
# the broadcast.
_add(η, offset) = Base.materialize(η) .+ offset
(E::Predictor)(θ) = _throw_parameters(E)

@noinline _throw_parameters(E::Predictor) = throw(
    ArgumentError(
        "the parameters of this formula are " * _shape_text(E.parameters) *
            ", and `coefnames` names them"
    )
)

@doc raw"""
The names of the coefficients and groups of `E`, a named tuple.

`coef` has a name for each coefficient, other than the intercept.

For a group such as `(1 | place)` they are the values of `place`, in the order
of `place.z`.

# Arguments
- `E`: the predictor, from [`predictor`](@ref).

# Examples

```jldoctest
using ComposableFormulas: predictor
using StatsModels

table = [(age = :child, place = :north), (age = :adult, place = :south)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), table)
coefnames(R)

# output

(coef = ["age: adult"], place = [:north, :south])
```
"""
StatsModels.coefnames(E::Predictor) =
    _apart(map(_public_labels, E.info.terms))
