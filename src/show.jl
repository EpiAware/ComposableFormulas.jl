# Effects print as the call that builds them, on one line.
function Base.show(io::IO, E::Effects)
    (; formula, rows, by) = E.info
    unit = rows == 1 ? "row" : "rows"
    print(io, "effects(@formula(", _text(formula), "), $rows $unit")
    return print(io, by === nothing ? ")" : "; by = $by)")
end

_text(f::FormulaTerm) = string(_text(f.lhs), " ~ ", _text(f.rhs))
_text(rhs::Tuple) = join(map(_text, rhs), " + ")
_text(t::Term) = string(t.sym)
_text(t::ConstantTerm) = string(t.n)
_text(t::InteractionTerm) = join(map(_text, t.terms), " & ")
_text(t::FunctionTerm) =
    _is_group(t) ? string("(", t.exorig, ")") : string(t.exorig)
_text(t) = string(t)
