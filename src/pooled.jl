# A term in which some parameters differ between groups, each worked out by a
# formula of its own with a row for each group. The term itself only sees the
# numbers, one for each group, and the formulas are ordinary `Predictor`.
struct Pooled
    part::Any
    formulas::NamedTuple
end
struct PooledNumbers{P, K, F <: Tuple}
    numbers::P
    formulas::NamedTuple{K, F}
end

parameters(p::Pooled) =
    merge(parameters(p.part), map(f -> f.info.parameters, p.formulas))
at_rows(p::Pooled, data) = PooledNumbers(at_rows(p.part, data), p.formulas)
function row_effects(p::PooledNumbers, θ)
    each = map(_evaluate, values(p.formulas), _own(p, θ))
    return row_effects(p.numbers, _with_own(p, θ, each))
end
# The parameters that have formulas.
_own(::PooledNumbers{<:Any, K}, θ) where {K} = values(NamedTuple{K}(θ))
_with_own(::PooledNumbers{<:Any, K}, θ, each) where {K} =
    merge(θ, NamedTuple{K}(each))
_join_part(p::PooledNumbers, θ) = _with_own(
    p, θ, map(_join_ordered, values(p.formulas), _own(p, θ))
)
_join_ordered(E, θ) = _join(E, NamedTuple{keys(E.parameters)}(θ))
_split_part(p::PooledNumbers, θ) =
    _with_own(p, θ, map(_to_public, values(p.formulas), _own(p, θ)))
_hold_part(p::Pooled, ps, given) = merge(
    _held(ps, given), NamedTuple{keys(p.formulas)}(
        map(keys(p.formulas), values(p.formulas)) do k, f
            _hold(f.info.terms, f.info.parameters, _given(given, k))
        end
    )
)
_drawn(p::Pooled, name) = [
    _drawn(p.part, name);
    [
        (k, path...) for (k, f) in pairs(p.formulas)
            for path in _drawn_in(f.info.terms)
    ]
]
labels(p::Pooled) = merge(_own_labels(p.part), map(coefnames, p.formulas))
_meaning(p::Pooled) = merge(
    _own_labels(p.part), map(f -> _meaning(f.info.terms), p.formulas)
)
_own_labels(part) = (;)
_own_labels(p::Groups) = (; z = p.levels)

# The parts, with those that `separate` has formulas for made `Pooled`.
function _pool(parts, separate, groups, table, levels)
    pooled = map(keys(parts)) do name
        formulas = get(separate, name, ())
        formulas isa NamedTuple || return parts[name]
        return _pooled(parts[name], name, formulas, groups[name], table, levels)
    end
    return NamedTuple{keys(parts)}(pooled)
end

function _pooled(part, term, formulas, group, table, levels)
    ps = parameters(part)
    each = map(keys(formulas)) do name
        path, formula = "$term.$name", formulas[name]
        rows = _group_rows(formula, group, path, table, levels)
        p = ps[name]
        n = length(first(rows))
        p isa Parameter{1} && p.size == (n,) || throw(
            ArgumentError(
                "`$path` is not one number for each " *
                    "`$(_column_name(group))`, so it cannot have a formula"
            )
        )
        E = predictor(formula, rows)
        _check_link(E, p, path)
        return E
    end
    return Pooled(part, NamedTuple{keys(formulas)}(each))
end

# A table with one row for each group, in the order of the groups.
function _group_rows(formula, grouping, path, table, levels)
    group = _column_name(grouping)
    columns(t) = Tables.columntable(_is_row(t) ? [t] : t)
    in_levels = all(in(keys(columns(levels))), grouping.columns)
    source = columns(in_levels ? levels : table)
    names = Tuple(union(grouping.columns, _column_names(formula.rhs)))
    i = findfirst(!in(keys(source)), names)
    i === nothing || throw(
        ArgumentError(
            "the formula of `$path` reads `$(names[i])`, and " *
                (in_levels && levels !== table ? "`levels`" : "the table") *
                " has no such column"
        )
    )
    data = NamedTuple{names}(map(k -> _column(source[k], k), names))
    data = _joined(data, grouping)
    level = _level(unique(data[group]), data[group], group)
    first_row = [findfirst(==(i), level) for i in 1:maximum(level; init = 0)]
    for (name, x) in pairs(data), i in eachindex(level)
        isequal(x[i], x[first_row[level[i]]]) || throw(
            ArgumentError(
                "`$name` in the formula of `$path` differs between rows of " *
                    "`$group = $(data[group][i])`, and needs one value for " *
                    "each `$group`"
            )
        )
    end
    return map(x -> x[first_row], data)
end

# Whether the link keeps the parameter in its range.
function _check_link(E, p, path)
    low, high = minmax(E.inverse(-30.0), E.inverse(30.0))
    low >= p.lower && high <= p.upper && return nothing
    name = last(split(path, "."))
    link = (p.lower, p.upper) == (0, Inf) ? "`log($name)`" :
        (p.lower, p.upper) == (0, 1) ? "`logit($name)`" :
        (p.lower, p.upper) == (-1, 1) ? "`atanh($name)`" :
        "a function of `$name` that keeps it there"
    throw(
        ArgumentError(
            "`$path` lies between $(p.lower) and $(p.upper), and its formula " *
                "can leave that range. Write $link on the left side"
        )
    )
end
