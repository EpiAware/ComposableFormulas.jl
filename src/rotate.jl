# == covariates that are correlated ==

# With `qr`, a fit works on uncorrelated numbers in place of the coefficients
# of the covariates, and on the intercept at the average covariates. This has
# what turns them into the coefficients, from the table the effects were built
# with.
struct Rotation
    "The intercept, if there is one, and then the covariates, in `fixed`."
    columns::Vector{Int}
    "What the numbers are multiplied by."
    turn::Matrix{Float64}
end

function _rotate(parts, priors, data)
    fixed = get(parts, :fixed, nothing)
    names = fixed === nothing ? String[] : labels(fixed)
    columns = fixed === nothing ? Int[] : _covariates(fixed.term.terms)
    length(columns) > 1 || throw(
        ArgumentError(
            "`qr` is for two or more covariates that are numbers, and the " *
                "formula has $(length(columns)). Leave it out"
        )
    )
    get(priors, :fixed, nothing) isa AbstractArray{<:Real} && throw(
        ArgumentError(
            "`qr` changes how `fixed` is estimated, and `priors` holds it " *
                "at numbers. Leave out `qr`"
        )
    )
    numbers = at_rows(fixed, data)
    X = numbers.X[:, indexin(columns, numbers.columns)]
    has_intercept = first(names) == "(Intercept)"
    rotation = _rotation(X, columns, names[columns], has_intercept)
    (; term, levels, numeric, centred) = fixed
    return merge(
        parts, (; fixed = Fixed(term, levels, numeric, centred, rotation))
    )
end

function _rotation(X, columns, names, has_intercept)
    n, k = size(X)
    average = has_intercept && n > 0 ? mean(X; dims = 1) : zeros(1, k)
    # Rows of zeros change nothing, and make `R` square with fewer rows than
    # covariates.
    R = qr([X .- average; zeros(k, k)]).R
    for (j, name) in enumerate(names)
        abs(R[j, j]) > 1.0e-10 * norm(view(X, :, j)) || throw(
            ArgumentError(
                "`qr` needs covariates that all add something, and `$name` " *
                    "follows from the ones before it, or is the same in " *
                    "every row. Remove it"
            )
        )
    end
    turn = inv(UpperTriangular(R)) .* sqrt(n)
    has_intercept || return Rotation(columns, turn)
    return Rotation(
        [1; columns], [1.0 -average * turn; zeros(k) turn]
    )
end

# The columns of the terms that only hold numbers.
function _covariates(terms)
    ends = cumsum(collect(Int, map(width, terms)))
    return reduce(
        vcat, (
            (last - width(t) + 1):last for (t, last) in zip(terms, ends)
                if _is_covariate(t)
        ); init = Int[]
    )
end
_is_covariate(t::InteractionTerm) = all(_is_covariate, t.terms)
_is_covariate(t) =
    !(t isa Union{CategoricalTerm, ConstantTerm, InterceptTerm})

# A rotation stands in `held` for `fixed`, with what a call needs of it.
struct Rotated
    "The place of each number, after those that were turned."
    at::Vector{Int}
    columns::Vector{Int}
    turn::Matrix{Float64}
end
function Rotated((; columns, turn)::Rotation, n)
    at = collect(length(columns) .+ (1:n))
    at[columns] .= eachindex(columns)
    return Rotated(at, columns, turn)
end
_read(p::Shape{1}, held::Rotated, x, i) = _read(p, nothing, x, i)
_turn(held, fixed) = fixed
_turn(held::Rotated, fixed) =
    vcat(held.turn * fixed[held.columns], fixed)[held.at]
# What a fit works on, from the coefficients.
function _turn_back(held::Rotated, fixed)
    x = float(collect(fixed))
    x[held.columns] = held.turn \ x[held.columns]
    return x
end
