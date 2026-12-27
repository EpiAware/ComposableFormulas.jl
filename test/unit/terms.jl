# A random walk, written as another package would.
@testsnippet Walks begin
    using ComposableFormulas: ComposableFormulas, Parameter, effects
    using Distributions, StatsModels

    struct Walk
        scale::Float64
    end
    struct WalkTerm
        scale::Float64
        column::Symbol
        days::UnitRange{Int}
        group::Union{Nothing, Symbol}
        levels::Vector
    end
    struct WalkNumbers
        scale::Float64
        at::Vector{CartesianIndex{2}}
    end
    function ComposableFormulas.read_term(
            w::Walk, columns, data, known, group = nothing
        )
        column = only(columns)
        days = UnitRange(extrema(known[column])...)
        levels = group === nothing ? [nothing] : unique(known[group])
        return WalkTerm(w.scale, column, days, group, levels)
    end
    ComposableFormulas.parameters(w::WalkTerm) = (
        σ = Parameter(; lower = 0, prior = Exponential(0.1)),
        share = Parameter(; lower = 0, upper = 1),
        z = Parameter(length(w.levels), length(w.days)),
    )
    function ComposableFormulas.at_rows(w::WalkTerm, data)
        day = data[w.column]
        i = findfirst(!in(w.days), day)
        i === nothing || throw(ArgumentError("no day $(day[i]), in row $i"))
        row = w.group === nothing ? fill(1, length(day)) :
            Int.(indexin(data[w.group], w.levels))
        step = day .- first(w.days) .+ 1
        return WalkNumbers(w.scale, CartesianIndex.(row, step))
    end
    function ComposableFormulas.row_effects(w::WalkNumbers, θ)
        steps = (w.scale * θ.σ * θ.share) .* θ.z
        return cumsum(steps; dims = 2)[w.at]
    end
    table = [(; place, day) for day in 1:4 for place in (:n, :s)]
    z = [0.5 -1.0 2.0 0.1; 1.0 0.2 -0.3 0.4]
end

@testitem "a term of another package works in a formula" setup = [Walks] begin
    trend = Walk(2.0)
    R = effects(@formula(log(R) ~ 1 + trend(day)), table)
    θ = (fixed = [0.3], trend = (σ = 0.4, share = 0.5, z = z[1:1, :]))
    walk = exp.(0.3 .+ cumsum(0.4 .* z[1, :]))
    @test (@inferred R(θ)) ≈ repeat(walk; inner = 2)
    @test sprint(show, R) ==
        "effects(@formula(log(R) ~ 1 + trend(day)), 8 rows)"
    @test coefnames(R) ==
        (fixed = ["(Intercept)"], trend = [:σ, :share, :z])

    # One for each place, as an array, and at other rows.
    R = effects(
        @formula(mu ~ 0 + (trend(day) | place)), table; by = (:place, :day)
    )
    θ = (; trend_place = (; σ = 0.4, share = 0.5, z))
    @test R(θ) ≈ cumsum(0.4 .* z; dims = 2)
    @test effects(R, (place = :s, day = 3))(θ) ≈ 0.4 * 0.9
    @test_throws "no day 9, in row 1" effects(R, (place = :s, day = 9))
    # Days to come are part of it when `levels` has them.
    seen = effects(
        @formula(mu ~ 0 + (trend(day) | place)), table[1:4]; levels = table
    )
    @test seen(θ) ≈ vec(R(θ))[1:4]
end

@testitem "the model can be made anywhere" setup = [Walks] begin
    # Inside a function, with settings of its own.
    function build(scale)
        own = Walk(scale)
        return effects(@formula(mu ~ 0 + own(day)), table)
    end
    θ = (; own = (σ = 0.4, share = 0.5, z = z[1:1, :]))
    @test build(3.0)(θ) ≈ 3 .* build(1.0)(θ)
    # An ordinary function of a column stays a fixed effect.
    R = effects(@formula(mu ~ 0 + sqrt(day)), table)
    @test R((; fixed = [2.0]))[end] == 4.0
end

@testitem "a term can tell the table from `levels`" begin
    using ComposableFormulas: ComposableFormulas, Parameter, effects
    using StatsModels

    # A slope from the average of the days in the table.
    struct Centred end
    struct CentredTerm
        column::Symbol
        middle::Float64
        last::Int
    end
    ComposableFormulas.read_term(::Centred, columns, data, known) =
        CentredTerm(
        only(columns), sum(data.day) / length(data.day), maximum(known.day)
    )
    ComposableFormulas.read_term(::Centred, columns, data, known, group) =
        CentredTerm(group, sum(data.day), maximum(known.day))
    ComposableFormulas.parameters(::CentredTerm) = (; slope = Parameter())
    ComposableFormulas.at_rows(t::CentredTerm, data) =
        data.day .- t.middle
    ComposableFormulas.row_effects(x::Vector{Float64}, θ) = θ.slope .* x

    line = Centred()
    days(n) = [(; day, place = :n) for day in 1:n]
    R = effects(@formula(mu ~ 0 + line(day)), days(3); levels = days(5))
    θ = (; line = (; slope = 2.0))
    @test R(θ) == [-2.0, 0.0, 2.0]
    @test effects(R, days(5))(θ) == [-2.0, 0.0, 2.0, 4.0, 6.0]
    @test R.info.terms.line.last == 5
    alone = effects(@formula(mu ~ 0 + line(day)), days(3))
    @test alone.info.terms.line.last == 3
    each = effects(
        @formula(mu ~ 0 + (line(day) | place)), days(3); levels = days(5)
    )
    @test each.info.terms.line_place == CentredTerm(:place, 6.0, 5)
end

@testitem "a term has priors and is fitted like others" setup = [Walks] begin
    using ComposableFormulas: priors
    using DistributionsInference
    using DistributionsInference: logdensity, reconstruct_rows, to_logdensity

    trend = Walk(1.0)
    f = @formula(mu ~ 1 + (trend(day) | place))
    R = effects(f, table; by = (:place, :day))
    @test priors(R).trend_place == (
        σ = Exponential(0.1), share = Uniform(0, 1),
        z = fill(Normal(0, 1), 2, 4),
    )
    @test [(r.name, r.support) for r in parameter_rows(R)] == [
        (:fixed, (-Inf, Inf)), (Symbol("trend_place.σ"), (0.0, Inf)),
        (Symbol("trend_place.share"), (0.0, 1.0)),
        (Symbol("trend_place.z"), (-Inf, Inf)),
    ]
    θ = (fixed = [0.3], trend_place = (; σ = 0.2, share = 0.7, z))
    x = vcat(0.3, 0.2, 0.7, vec(z))
    @test (@inferred reconstruct_rows(R, x)) == R(θ)
    y = R(θ) .+ 0.1
    score(mu, y) = sum(logpdf.(Normal.(mu, 0.5), y))
    byhand = logpdf(Normal(), 0.3) + logpdf(Exponential(0.1), 0.2) +
        sum(logpdf.(Normal(), z)) + score(R(θ), y)
    @test logdensity(to_logdensity(R, y; loglik = score), x) ≈ byhand

    held = effects(
        f, table; by = (:place, :day),
        priors = (; trend_place = (; share = 0.7, z))
    )
    @test (@inferred reconstruct_rows(held, [0.3, 0.2])) == R(θ)
end

@testitem "errors about terms say what to write" setup = [Walks] begin
    using ComposableFormulas: priors

    trend = Walk(1.0)
    f = @formula(mu ~ 0 + trend(day))
    R = effects(f, table)
    @test_throws "share = 1 number, z = [1 × 4 numbers])" R(
        (; walk = 1)
    )
    good = (σ = 0.1, share = 0.5, z = z[1:1, :])
    @test_throws "`trend.z` has size 2 × 4" R((; trend = (; good..., z)))
    @test_throws "`trend.z` has to be an array of size 1 × 4" R(
        (; trend = (; good..., z = z[1, :]))
    )
    @test_throws "`trend.σ` has to be one number" R(
        (; trend = (; good..., σ = [1.0]))
    )
    @test_throws "`trend.share` cannot go below 0 or above 1" priors(
        effects(f, table; priors = (; trend = (; share = Normal())))
    )
    @test_throws "`(trend(day) | group)`" effects(
        @formula(mu ~ place & trend(day)), table
    )
    struct Alone end
    ComposableFormulas.read_term(::Alone, columns, data, known) = columns
    alone = Alone()
    @test_throws "cannot have one for each `place`" effects(
        @formula(mu ~ (alone(day) | place)), table
    )
    @test_throws "needs `1` or the name of one column" effects(
        @formula(mu ~ (sqrt(day) | place)), table
    )
    @test_throws "called `trend`" effects(
        @formula(mu ~ trend(day) + trend(week)),
        [(; day, week = day) for day in 1:4]
    )
    @test_throws "has to be below" Parameter(; lower = 1, upper = 0)
end
