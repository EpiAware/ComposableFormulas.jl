# == covariates that are correlated ==

# With `qr`, a fit works on uncorrelated numbers in place of the coefficients
# of the covariates, and on the intercept at the average covariates. This has
# what turns them into the coefficients, from the table the effects were built
# with.
struct Rotation
    "The intercept, if it is estimated, and then the covariates, among the
    coefficients that are estimated."
    columns::Vector{Int}
    "What the numbers are multiplied by."
    turn::Matrix{Float64}
    "Whether the intercept is the one at the average covariates."
    has_average::Bool
end

function _rotate(parts, priors, data)
    all_coefs = get(parts, :coef, nothing)
    names = all_coefs === nothing ? String[] : labels(all_coefs)
    columns = all_coefs === nothing ? Int[] : _covariates(all_coefs.term.terms)
    is_free = all_coefs === nothing ? Bool[] : _is_free(all_coefs, priors)
    get(priors, :coef, nothing) isa AbstractArray{<:Real} && throw(
        ArgumentError(
            "`qr` changes how `coef` is estimated, and `priors` holds it " *
                "at numbers. Leave out `qr`"
        )
    )
    filter!(j -> is_free[j], columns)
    length(columns) > 1 || throw(
        ArgumentError(
            "`qr` is for two or more covariates that are numbers, and the " *
                "formula has $(length(columns)) to estimate. Leave it out"
        )
    )
    numbers = at_rows(all_coefs, data)
    X = numbers.X[:, indexin(columns, numbers.columns)]
    has_intercept = first(names) == "(Intercept)" && first(is_free)
    rotation = _rotation(
        X, cumsum(is_free)[columns], names[columns], has_intercept
    )
    (; term, levels, numeric, centred) = all_coefs
    return merge(
        parts,
        (; coef = Coefficients(term, levels, numeric, centred, rotation))
    )
end

function _rotation(X, columns, names, has_intercept)
    n, k = size(X)
    average = has_intercept ? mean(X; dims = 1) : zeros(1, k)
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
    has_intercept || return Rotation(columns, turn, false)
    return Rotation(
        [1; columns], [1.0 -average * turn; zeros(k) turn], true
    )
end

# The columns of the terms that only hold numbers.
function _covariates(terms)
    columns, last = Int[], 0
    for t in terms
        _is_covariate(t) && append!(columns, last .+ (1:width(t)))
        last += width(t)
    end
    return columns
end
_is_covariate(t::InteractionTerm) = all(_is_covariate, t.terms)
_is_covariate(t) =
    !(t isa Union{CategoricalTerm, ConstantTerm, InterceptTerm})

# A rotation stands in `held` for `coef`, with what a call needs of it.
struct Rotated
    "The place of each number, after those that were turned."
    at::Vector{Int}
    columns::Vector{Int}
    turn::Matrix{Float64}
    has_average::Bool
end
function Rotated((; columns, turn, has_average)::Rotation, n)
    at = collect(length(columns) .+ (1:n))
    at[columns] .= eachindex(columns)
    return Rotated(at, columns, turn, has_average)
end
_read(p::Shape{1}, held::Rotated, x, i) = _read(p, nothing, x, i)
_turn(held, coef) = coef
_turn(held::Rotated, coef) =
    vcat(held.turn * coef[held.columns], coef)[held.at]
# What a fit works on, from the coefficients.
function _turn_back(held::Rotated, coef)
    x = float(collect(coef))
    x[held.columns] = held.turn \ x[held.columns]
    return x
end
