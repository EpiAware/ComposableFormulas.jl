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

_arrangement(::Nothing, data) = AsRows()
_arrangement(by::Symbol, data) = _arrangement((by,), data)
function _arrangement(by::Tuple{Vararg{Symbol}}, data)
    allunique(by) && !isempty(by) || throw(
        ArgumentError("`by` needs one or more different columns, and got $by")
    )
    known = map(k -> _in_order(data[k]), by)
    places = map((k, l) -> _level(l, data[k], k), by, known)
    size = map(length, known)
    order = zeros(Int, size)
    for (i, at) in enumerate(zip(places...))
        order[at...] == 0 || throw(
            ArgumentError(
                "rows $(order[at...]) and $i are both for " *
                    _place_text(by, known, at) * ". `by` needs one row for each"
            )
        )
        order[at...] = i
    end
    gap = findfirst(iszero, order)
    gap === nothing || throw(
        ArgumentError(
            "there is no row for " * _place_text(by, known, Tuple(gap)) *
                ". `by` needs one row for each"
        )
    )
    rows = vec(order)
    return AsArray(issorted(rows) ? nothing : rows, size)
end
_arrangement(by, data) = throw(
    ArgumentError("`by` is a tuple of columns, as in `by = (:place, :day)`")
)

# Numbers and dates go from the first to the last, and groups stay in the order
# they appear in.
_in_order(x::AbstractVector{<:Union{Real, TimeType}}) = sort(unique(x))
_in_order(x) = unique(x)

_place_text(by, known, at) =
    join(("`$k = $(l[i])`" for (k, l, i) in zip(by, known, at)), ", ")

# A single row, as one named tuple of values.
_is_row(table) = false
_is_row(table::NamedTuple) = !isempty(table) &&
    !any(x -> x isa Union{AbstractArray, Tuple}, values(table))
