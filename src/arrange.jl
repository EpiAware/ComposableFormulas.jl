# How the numbers of the rows are given back: as they are, as an array over
# some columns, or as the one number of a single row.
struct AsRows end
struct AsNumber end
struct AsArray{N, O <: Union{Nothing, Vector{Int}}}
    # The row of each element, or `nothing` when the rows are in order already.
    order::O
    size::Dims{N}
end

_arrange(::AsRows, x) = x
_arrange(::AsNumber, x) = only(x)
_arrange(a::AsArray{<:Any, Nothing}, x) = reshape(x, a.size)
_arrange(a::AsArray, x) = reshape(x[a.order], a.size)

# `by` as a tuple of sides. Each is the name of a column, or a table with a row
# for each group, whose columns are copied so that the order cannot change.
_sides(::Nothing) = nothing
_sides(by::Symbol) = (by,)
function _sides(by::Tuple)
    isempty(by) && _throw_by()
    sides = map(_side, by)
    names = _by_columns(sides)
    allunique(names) || throw(
        ArgumentError(
            "`by` needs different columns, and has " * _list(names)
        )
    )
    return sides
end
_sides(by) = _throw_by()
_throw_by() = throw(
    ArgumentError(
        "`by` is a tuple of columns, as in `by = (:place, :day)`. A table " *
            "with a row for each group can be one of them, as in " *
            "`by = (groups, :day)`"
    )
)
_side(name::Symbol) = name
function _side(table)
    Tables.istable(table) || _throw_by()
    given = Tables.columntable(table)
    isempty(given) &&
        throw(ArgumentError("the table of groups in `by` has no columns"))
    all(x -> x isa AbstractVector, given) || _throw_by()
    columns = map(collect, given)
    rows, index = _tuples(columns), _index_of(columns)
    i = findfirst(i -> index[rows[i]] != i, eachindex(rows))
    i === nothing || throw(
        ArgumentError(
            "the table of groups in `by` has $(_group_text(columns, i)) " *
                "twice. It needs one row for each group"
        )
    )
    return columns
end
_tuples(columns) = collect(zip(values(columns)...))
# Of the first row, if one is there twice.
function _index_of(columns)
    index = Dict{Any, Int}()
    foreach(((i, row),) -> get!(index, row, i), pairs(_tuples(columns)))
    return index
end
_group_text(columns, i) =
    join(("`$k = $(x[i])`" for (k, x) in pairs(columns)), ", ")

_by_columns(::Nothing) = ()
_by_columns(sides) = Symbol[
    k for side in sides for k in (side isa Symbol ? (side,) : keys(side))
]

_arrangement(::Nothing, data) = AsRows()
function _arrangement(sides::Tuple, data)
    each = map(side -> _places(side, data), sides)
    places, size = map(first, each), map(e -> length(last(e)), each)
    text(at) = join((e[2][i] for (e, i) in zip(each, at)), ", ")
    order = zeros(Int, size)
    for (i, at) in enumerate(zip(places...))
        order[at...] == 0 || throw(
            ArgumentError(
                "rows $(order[at...]) and $i are both for $(text(at)). `by` " *
                    "needs one row for each"
            )
        )
        order[at...] = i
    end
    gap = findfirst(iszero, order)
    gap === nothing || throw(
        ArgumentError(
            "there is no row for $(text(Tuple(gap))). `by` needs one row " *
                "for each"
        )
    )
    rows = vec(order)
    return AsArray(issorted(rows) ? nothing : rows, size)
end

# The place of each row along one side, and what each place is.
function _places(name::Symbol, data)
    known = _in_order(data[name])
    return _level(known, data[name], name), ["`$name = $l`" for l in known]
end
function _places(groups::NamedTuple, data)
    index = _index_of(groups)
    rows = _tuples(data[keys(groups)])
    i = findfirst(r -> !haskey(index, r), rows)
    i === nothing || throw(
        ArgumentError(
            "row $i is for $(_group_text(data[keys(groups)], i)), which is " *
                "not in the table of groups in `by`"
        )
    )
    return Int[index[r] for r in rows],
        [_group_text(groups, i) for i in 1:length(index)]
end

# Numbers and dates go from the first to the last, and groups stay in the order
# they appear in.
_in_order(x::AbstractVector{<:Union{Real, TimeType}}) = sort(unique(x))
_in_order(x) = unique(x)

# A single row, as one named tuple of values.
_is_row(table) = false
_is_row(table::NamedTuple) = !isempty(table) &&
    !any(x -> x isa Union{AbstractArray, Tuple}, values(table))
