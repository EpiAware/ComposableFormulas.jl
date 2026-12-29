# Effects print as the call that builds them, on one line.
function Base.show(io::IO, E::Predictor)
    (; formula, rows, by, centred, separate, qr) = E.info
    unit = rows == 1 ? "row" : "rows"
    print(io, "predictor(@formula(", _text(formula), "), $rows $unit")
    options = String[]
    by === nothing || push!(options, "by = $(_by_text(by))")
    centred === nothing || push!(options, "centred = $(_centred_text(centred))")
    isempty(separate) || push!(options, "separate = " * _text(separate))
    qr && push!(options, "qr = true")
    isempty(options) || print(io, "; ", join(options, ", "))
    return print(io, ")")
end

_text(t::NamedTuple) =
    "(; " * join(("$k = $(_inside(v))" for (k, v) in pairs(t)), ", ") * ")"
_text(name::Symbol) = repr(name)
_text(names::Tuple{Symbol, Vararg{Symbol}}) = repr(names)
_by_text(sides) = length(sides) == 1 ? _side_text(only(sides)) :
    "(" * join(map(_side_text, sides), ", ") * ")"
_side_text(name::Symbol) = repr(name)
_side_text(groups::NamedTuple) =
    "$(length(first(groups))) groups of " * join(keys(groups), " & ")
_centred_text(group) = repr(group)
_centred_text(centred::NamedTuple{K}) where {K} =
    "(; $(only(K)) = $(_rule_text(only(centred))))"
_rule_text(names) = repr(names)
_rule_text(rule::Function) = "n -> …"
_rule_text(rule::Base.Fix2) = "$(rule.f)($(rule.x))"
_text(f::FormulaTerm) = string(_text(f.lhs), " ~ ", _text(f.rhs))
_text(rhs::Tuple) = join(map(_text, rhs), " + ")
_text(t::Term) = string(t.sym)
_text(t::ConstantTerm) = string(t.n)
_text(t::InteractionTerm) = join(map(_text, t.terms), " & ")
_text(t::FunctionTerm) =
    _is_loose(t.exorig) ? string("(", t.exorig, ")") : string(t.exorig)
# Whether an expression needs brackets inside a sum, as `x > 3` does.
_is_loose(e) = length(e.args) > 2 && Base.isbinaryoperator(first(e.args)) &&
    Base.operator_precedence(first(e.args)) <= Base.operator_precedence(:+)
_text(t) = string(t)
_inside(f::FormulaTerm) = "@formula(" * _text(f) * ")"
_inside(x) = _text(x)
