# The names that `uncertain` and `priors` use for the coefficients, which are
# those of the formula: `age["Old"]`, `age["Old"] & week` and `log(x)`.

function value_paths(E::Predictor, row)
    path = _path_of(row)
    last(path) === :coef || return _own_paths(row, path)
    coef = _terms_at(E.info.terms, Base.front(path)).coef
    steps = mapreduce(_steps, vcat, _processed(coef); init = Any[])
    return [(Base.front(path)..., step) for step in steps]
end
# For other arrays, the name with what each number is for.
function _own_paths(row, path)
    row.value isa AbstractArray && !row.together || return [path]
    each = something(row.labels, CartesianIndices(row.value))
    return [
        (Base.front(path)..., Level(last(path), _index(label)))
            for label in vec(collect(each))
    ]
end
_index(label) = label
_index(i::CartesianIndex{1}) = i[1]

# The terms of the formula that a parameter is in, which can be inside a term.
_terms_at(terms, ::Tuple{}) = terms
_terms_at(terms, path) = _terms_at(
    terms[path[1]].formulas[path[2]].info.terms, path[3:end]
)

# The name of each coefficient of a term, in their order.
_steps(::InterceptTerm) = Any[]
_steps(t::FunctionTerm) = Any[string(t.exorig)]
_steps(t::InteractionTerm) = Any[
    Cell(collect(Any, parts))
        for parts in vec(collect(Iterators.product(map(_steps, t.terms)...)))
]
_steps(t::CategoricalTerm) = Any[
    Level(t.sym, level) for level in t.contrasts.levels
        if _column_of_level(t)[level] != 0
]
_steps(t) = Any[t.sym]

# What to add to the error for a name that is not there.
function path_hint(E::Predictor, path)
    drawn, rows = _drawn_names(E), _public_rows(E)
    if Symbol(join(path, ".")) in drawn
        inside = "$(join(Base.front(path), "."))."
        others = [
            row.name for row in rows
                if !(row.name in drawn) && startswith(string(row.name), inside)
        ]
        return isempty(others) ? "" : "Set " * _list(others) * " instead. "
    end
    return _hint(E.info.terms, path)
end
function _hint(terms, path::Tuple)
    isempty(path) && return ""
    if length(path) > 2 && first(path) isa Symbol
        term = get(terms, first(path), nothing)
        term isa Pooled && haskey(term.formulas, path[2]) || return ""
        return _hint(term.formulas[path[2]].info.terms, path[3:end])
    end
    length(path) == 1 || return ""
    return _hint_for(terms, only(path))
end
_hint_for(terms, step) = ""
function _hint_for(terms, name::Symbol)
    haskey(terms, name) || return ""
    return "`$name` is a term with parameters of its own. "
end
function _hint_for(terms, (; name, level)::Level)
    for t in (haskey(terms, :coef) ? _processed(terms.coef) : ())
        t isa Union{CategoricalTerm, ContinuousTerm} && t.sym === name ||
            continue
        t isa CategoricalTerm || return "`$name` is a number, with one " *
            "coefficient, `$name`. "
        get(_column_of_level(t), level, 1) == 0 && return "The other " *
            "values of `$name` are compared with this one. "
        return "`$name` has " * _list(t.contrasts.levels) * ". "
    end
    return ""
end
