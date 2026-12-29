# A random walk, written as another package would.
@testsnippet Walks begin
    using ComposableFormulas: ComposableFormulas, Parameter, predictor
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
    ComposableFormulas.model_priors(::WalkTerm) = (:z,)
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
    R = predictor(@formula(log(R) ~ 1 + trend(day)), table)
    θ = (intercept = 0.3, trend = (σ = 0.4, share = 0.5, z = z[1:1, :]))
    walk = exp.(0.3 .+ cumsum(0.4 .* z[1, :]))
    @test (@inferred R(θ)) ≈ repeat(walk; inner = 2)
    @test sprint(show, R) ==
        "predictor(@formula(log(R) ~ 1 + trend(day)), 8 rows)"
    @test coefnames(R) ==
        (; trend = [:σ, :share, :z])

    # One for each place, as an array, and at other rows.
    R = predictor(
        @formula(mu ~ 0 + (trend(day) | place)), table; by = (:place, :day)
    )
    θ = (; trend_place = (; σ = 0.4, share = 0.5, z))
    @test R(θ) ≈ cumsum(0.4 .* z; dims = 2)
    @test predictor(R, (place = :s, day = 3))(θ) ≈ 0.4 * 0.9
    @test_throws "no day 9, in row 1" predictor(R, (place = :s, day = 9))
    # Days to come are part of it when `levels` has them.
    seen = predictor(
        @formula(mu ~ 0 + (trend(day) | place)), table[1:4]; levels = table
    )
    @test seen(θ) ≈ vec(R(θ))[1:4]
end

@testitem "the model can be made anywhere" setup = [Walks] begin
    # Inside a function, with settings of its own.
    function build(scale)
        own = Walk(scale)
        return predictor(@formula(mu ~ 0 + own(day)), table)
    end
    θ = (; own = (σ = 0.4, share = 0.5, z = z[1:1, :]))
    @test build(3.0)(θ) ≈ 3 .* build(1.0)(θ)
    # An ordinary function of a column stays a coefficient.
    R = predictor(@formula(mu ~ 0 + sqrt(day)), table)
    @test R((; coef = [2.0]))[end] == 4.0
end

@testitem "a term can tell the table from `levels`" begin
    using ComposableFormulas: ComposableFormulas, Parameter, predictor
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
    R = predictor(@formula(mu ~ 0 + line(day)), days(3); levels = days(5))
    θ = (; line = (; slope = 2.0))
    @test R(θ) == [-2.0, 0.0, 2.0]
    @test predictor(R, days(5))(θ) == [-2.0, 0.0, 2.0, 4.0, 6.0]
    @test R.info.terms.line.last == 5
    alone = predictor(@formula(mu ~ 0 + line(day)), days(3))
    @test alone.info.terms.line.last == 3
    each = predictor(
        @formula(mu ~ 0 + (line(day) | place)), days(3); levels = days(5)
    )
    @test each.info.terms.line_place == CentredTerm(:place, 6.0, 5)
end

@testitem "a term has priors and is fitted like others" setup = [Walks] begin
    using InferenceAdapters: priors, uncertain
    using InferenceAdapters
    using InferenceAdapters: logdensity, reconstruct_rows, to_logdensity

    trend = Walk(1.0)
    f = @formula(mu ~ 1 + (trend(day) | place))
    R = predictor(f, table; by = (:place, :day))
    @test priors(R).trend_place.σ == Exponential(0.1)
    @test priors(R).trend_place.share == Uniform(0, 1)
    @test last(parameter_rows(R)).prior == Normal(0, 1)
    @test [(r.name, r.support) for r in parameter_rows(R)] == [
        (:intercept, (-Inf, Inf)), (Symbol("trend_place.σ"), (0.0, Inf)),
        (Symbol("trend_place.share"), (0.0, 1.0)),
        (Symbol("trend_place.z"), (-Inf, Inf)),
    ]
    θ = (intercept = 0.3, trend_place = (; σ = 0.2, share = 0.7, z))
    x = vcat(0.3, 0.2, 0.7, vec(z))
    @test (@inferred reconstruct_rows(R, x)) == R(θ)
    y = R(θ) .+ 0.1
    score(mu, y) = sum(logpdf.(Normal.(mu, 0.5), y))
    byhand = logpdf(Normal(), 0.3) + logpdf(Exponential(0.1), 0.2) +
        sum(logpdf.(Normal(), z)) + score(R(θ), y)
    @test logdensity(to_logdensity(R, y; loglik = score), x) ≈ byhand

    held = uncertain(R; trend_place = (; share = 0.7))
    @test (@inferred reconstruct_rows(held, x[[1:2; 4:end]])) == R(θ)
    # Without names every known number gets the prior of the term again.
    @test priors(uncertain(held)).trend_place.share == Uniform(0, 1)
    held = uncertain(R; trend_place = (; σ = 0.2))
    @test priors(uncertain(held)).trend_place.σ == Exponential(0.1)
end

@testitem "errors about terms say what to write" setup = [Walks] begin
    using InferenceAdapters: uncertain

    trend = Walk(1.0)
    f = @formula(mu ~ 0 + trend(day))
    R = predictor(f, table)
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
    @test_throws "`trend.share` cannot go below 0 or above 1" uncertain(
        predictor(f, table), (:trend, :share) => Normal()
    )
    @test_throws "`(trend(day) | group)`" predictor(
        @formula(mu ~ place & trend(day)), table
    )
    struct Alone end
    ComposableFormulas.read_term(::Alone, columns, data, known) = columns
    alone = Alone()
    @test_throws "cannot have one for each `place`" predictor(
        @formula(mu ~ (alone(day) | place)), table
    )
    @test_throws "needs `1` or the name of one column" predictor(
        @formula(mu ~ (sqrt(day) | place)), table
    )
    @test_throws "called `trend`" predictor(
        @formula(mu ~ trend(day) + trend(week)),
        [(; day, week = day) for day in 1:4]
    )
    @test_throws "has to be below" Parameter(; lower = 1, upper = 0)
end

@testitem "each group can have a parameter of its own" setup = [Walks] begin
    using InferenceAdapters: priors, uncertain
    using InferenceAdapters: estimated_rows, reconstruct_rows

    # Noise around zero, with one `σ` or one for each group.
    struct Noise end
    struct NoiseTerm
        group::Symbol
        levels::Vector
        separate::Bool
    end
    ComposableFormulas.read_term(::Noise, columns, data, known) = nothing
    function ComposableFormulas.read_term(
            ::Noise, columns, data, known, group; separate = ()
        )
        separate in ((), (:σ,)) || throw(ArgumentError("only `σ`"))
        return NoiseTerm(group, unique(known[group]), !isempty(separate))
    end
    ComposableFormulas.parameters(n::NoiseTerm) = (;
        σ = n.separate ? Parameter(length(n.levels); lower = 0) :
            Parameter(; lower = 0),
    )
    ComposableFormulas.model_priors(::NoiseTerm) = ()
    ComposableFormulas.at_rows(n::NoiseTerm, data) =
        Int.(indexin(data[n.group], n.levels))
    ComposableFormulas.row_effects(at::Vector{Int}, θ) =
        θ.σ isa Real ? fill(θ.σ, length(at)) : θ.σ[at]

    noise = Noise()
    f = @formula(mu ~ 0 + (noise(day) | place))
    @test predictor(f, table)((; noise_place = (; σ = 2.0))) == fill(2.0, 8)
    for name in (:σ, (:σ,))
        E = predictor(f, table; separate = (; noise_place = name))
        θ = (; noise_place = (; σ = [1.0, 3.0]))
        @test E(θ) == repeat([1.0, 3.0], 4)
        @test predictor(E, table[2])(θ) == 3.0
        # One of them can be held, or have a prior of its own.
        held = uncertain(E, (:noise_place, :σ, 2) => 3.0)
        @test priors(held).noise_place.σ[2] == 3.0
        @test length(only(estimated_rows(held)).value) == 1
        @test reconstruct_rows(held, [1.0]) == E(θ)
    end
    E = predictor(f, table; separate = (; noise_place = :σ))
    @test endswith(sprint(show, E), "; separate = (; noise_place = :σ))")

    given(f, separate) = predictor(f, table; separate)
    trend = Walk(1.0)
    walks = @formula(mu ~ 1 + (trend(day) | place))
    @test_throws "only `σ`" given(f, (; noise_place = :z))
    @test_throws "not support `separate`" given(walks, (; trend_place = :σ))
    @test_throws "names the term `trend`" given(walks, (; trend = :σ))
    @test_throws "has no groups" given(
        @formula(mu ~ 0 + trend(day)), (; trend = :σ)
    )
    @test_throws "`place` cannot have" given(
        @formula(mu ~ 1 + (1 | place)), (; place = :σ)
    )
    @test_throws "`coef` cannot have" given(walks, (; coef = :σ))
    for wrong in (:σ, (; trend_place = ()), (; trend_place = "σ"))
        @test_throws "`separate = (; trend_place = :σ)`" given(walks, wrong)
    end
end

@testsnippet OwnWalks begin
    using ComposableFormulas: ComposableFormulas, Parameter, predictor
    using InferenceAdapters: priors, uncertain
    using Distributions, StatsModels

    # A walk for each group, with one `σ` or one each.
    struct OwnWalk end
    struct OwnWalkTerm
        group::Symbol
        levels::Vector
        days::Int
        separate::Bool
    end
    ComposableFormulas.read_term(
        ::OwnWalk, columns, data, known, group; separate = ()
    ) = OwnWalkTerm(
        group, unique(known[group]), maximum(known[only(columns)]),
        !isempty(separate)
    )
    ComposableFormulas.parameters(w::OwnWalkTerm) = (
        σ = w.separate ? Parameter(length(w.levels); lower = 0) :
            Parameter(; lower = 0),
        z = Parameter(length(w.levels), w.days),
    )
    ComposableFormulas.at_rows(w::OwnWalkTerm, data) =
        CartesianIndex.(Int.(indexin(data[w.group], w.levels)), data.day)
    ComposableFormulas.row_effects(at::Vector{<:CartesianIndex}, θ) =
        cumsum(θ.σ .* θ.z; dims = 2)[at]
    ComposableFormulas.model_priors(::OwnWalkTerm) = (:z,)
    walk = OwnWalk()

    # A term without groups, for the inner formula.
    struct Bend end
    struct BendTerm end
    ComposableFormulas.read_term(::Bend, columns, data, known) = BendTerm()
    ComposableFormulas.parameters(::BendTerm) = (; height = Parameter())
    ComposableFormulas.at_rows(::BendTerm, data) = Float64.(data.size)
    ComposableFormulas.row_effects(x::Vector{Float64}, θ) = θ.height .* x .^ 2
    bend = Bend()

    places = [:n, :s, :e, :w]
    region = (n = :up, s = :down, e = :up, w = :down)
    sizes = (n = 1.0, s = 2.0, e = 0.5, w = 1.5)
    rows(places) = [
        (; place, day, region = region[place], size = sizes[place])
            for day in 1:3 for place in places
    ]
    # Place `w` has no rows.
    table = rows(places[1:3])
    levels = rows(places)
    z = [sin(i + 2j) for i in 1:4, j in 1:3]
end

@testitem "a group parameter can have a formula" setup = [OwnWalks] begin
    using InferenceAdapters: Level, estimated_rows, logdensity, parameter_rows,
        to_logdensity
    f = @formula(log(R) ~ 1 + (1 | place) + (walk(day) | place))
    inner = @formula(log(σ) ~ 1 + region + bend(size) + (1 | place))
    separate = (; walk_place = (; σ = inner))
    E = predictor(f, table; levels, separate)
    u, v = [0.3, -0.2, 0.5, 0.1], [0.4, 0.1, -0.6, 0.2]
    θ = (
        intercept = 0.2, place = (σ = 0.5, z = u),
        walk_place = (;
            σ = (
                intercept = -1.0, coef = [0.3], bend = (; height = 0.1),
                place = (σ = 0.7, z = v),
            ), z,
        ),
    )
    spread = [
        exp(-1 + 0.3 * (region[p] == :down) + 0.1 * sizes[p]^2 + 0.7 * v[i])
            for (i, p) in enumerate(places)
    ]
    walks = cumsum(spread .* z; dims = 2)
    by_hand(rows) = [
        exp(0.2 + 0.5 * u[i] + walks[i, r.day])
            for r in rows for i in findfirst(==(r.place), places)
    ]
    @test (@inferred E(θ)) ≈ by_hand(table)
    # Other rows need no columns of the inner formula.
    few = [(; r.place, r.day) for r in levels]
    @test predictor(E, few)(θ) ≈ by_hand(few)
    @test coefnames(E).walk_place.σ.coef == ["region: down"]
    @test endswith(
        sprint(show, E), "; separate = (; walk_place = (; σ = @formula(" *
            "log(σ) ~ 1 + region + bend(size) + (1 | place)))))"
    )

    law = Normal(-2, 1)
    given = uncertain(E, (:walk_place, :σ, :intercept) => law)
    @test priors(given).walk_place.σ.intercept == law
    @test priors(given).walk_place.σ.region[:down] == Normal(0, 1)
    # Numbers and priors inside the term, against the parameters by hand.
    known = uncertain(
        E, (:walk_place, :σ, Level(:region, :down)) => 0.3,
        (:walk_place, :σ, :bend, :height) => Laplace(0, 1)
    )
    y = E(θ)
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    half = truncated(Normal(0, 0.5); lower = 0)
    (; intercept, place) = θ.walk_place.σ
    byhand = sum(logpdf.(Normal(), [0.2; u; vec(θ.walk_place.z); -1.0; v])) +
        logpdf(half, 0.5) + logpdf(half, place.σ) + logpdf(Laplace(0, 1), 0.1)
    names = [row.name for row in estimated_rows(known)]
    values = Dict(
        :intercept => θ.intercept, Symbol("place.σ") => θ.place.σ,
        Symbol("place.z") => θ.place.z,
        Symbol("walk_place.σ.intercept") => intercept,
        Symbol("walk_place.σ.bend.height") => 0.1,
        Symbol("walk_place.σ.place.σ") => place.σ,
        Symbol("walk_place.σ.place.z") => place.z,
        Symbol("walk_place.z") => θ.walk_place.z
    )
    x = reduce(vcat, [vec(collect(values[name])) for name in names])
    problem = to_logdensity(known, y; loglik = normal)
    @test logdensity(problem, x) ≈ byhand + normal(E(θ), y)
    labels = Dict(
        row.name => row.labels for row in parameter_rows(E)
    )
    @test labels[Symbol("walk_place.σ.coef")] ==
        ["region: down (against region: up)"]
    @test labels[Symbol("walk_place.σ.place.z")] == places
    @test_throws "no `walk_place.σ.incept`" uncertain(
        E, (:walk_place, :σ, :incept) => Normal()
    )
end

@testitem "places can have a spread for each region" setup = [OwnWalks] begin
    separate = (; place = (; σ = @formula(log(σ) ~ 0 + region)))
    E = predictor(@formula(mu ~ 0 + (1 | place)), table; levels, separate)
    u = [0.3, -0.2, 0.5, 0.1]
    θ = (; place = (; σ = (; coef = log.([0.5, 2.0])), z = u))
    @test predictor(E, levels[1:4])(θ) ≈ [0.5, 2.0, 0.5, 2.0] .* u
    @test coefnames(E).place ==
        (z = places, σ = (; coef = ["region: up", "region: down"]))
end

@testitem "errors about formulas for parameters" setup = [OwnWalks] begin
    f = @formula(mu ~ 1 + (1 | place) + (walk(day) | place))
    given(formula; name = :walk_place, table = table, levels = levels) =
        predictor(
        f, table; levels, separate = NamedTuple{(name,)}(((; σ = formula),))
    )
    @test_throws "Write `log(σ)` on the left" given(
        @formula(σ ~ 1 + (1 | place))
    )
    @test_throws "`day` in the formula of `walk_place.σ` differs" given(
        @formula(log(σ) ~ 1 + day)
    )
    @test_throws "reads `wealth`, and `levels` has no such column" given(
        @formula(log(σ) ~ 1 + wealth)
    )
    @test_throws "has an effect for each `place`" given(
        @formula(log(σ) ~ 1 + (1 | place)); name = :place
    )
    @test_throws "has an effect for each `place`" given(
        @formula(log(σ) ~ 0 + place); name = :place
    )
    @test_throws "in both `centred` and `separate`" predictor(
        f, table; levels, centred = :place,
        separate = (; place = (; σ = @formula(log(σ) ~ 0 + region)))
    )
    @test_throws "write a formula" predictor(
        f, table; levels, separate = (; walk_place = (; σ = :σ))
    )

    # A model that gives one number, whatever it is asked.
    struct Stubborn end
    ComposableFormulas.read_term(
        ::Stubborn, columns, data, known, group; separate = ()
    ) = ComposableFormulas.read_term(walk, columns, data, known, group)
    stubborn = Stubborn()
    @test_throws "not one number for each `place`" predictor(
        @formula(mu ~ 1 + (stubborn(day) | place)), table; levels,
        separate = (;
            stubborn_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))),
        )
    )
end

@testitem "a series beside an intercept alone" setup = [OwnWalks] begin
    # A column of ones takes the path through the matrix of covariates.
    ones_too = [(; row..., one = 1.0) for row in table]
    wide = [(; row..., one = 1.0) for row in levels]
    intercept, v = 0.4, [0.4, 0.1, -0.6, 0.2]
    build(f; keywords...) = predictor(f, ones_too; levels = wide, keywords...)
    alone = @formula(log(R) ~ 1 + (walk(day) | place))
    column = @formula(log(R) ~ 0 + one + (walk(day) | place))
    own = (; walk_place = :σ)
    one_size = (; walk_place = (; σ = @formula(log(σ) ~ 1)))
    pooled = (; walk_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))))
    cases = (
        (;) => 0.3, own => exp.(v), one_size => (; intercept = 0.2),
        pooled => (intercept = 0.2, place = (σ = 0.5, z = v)),
    )
    for (separate, σ) in cases, by in (nothing, (:place, :day))
        θ = (; intercept, walk_place = (; σ, z))
        E = build(alone; separate, by)
        as_column = (; coef = [intercept], walk_place = (; σ, z))
        @test (@inferred E(θ)) ≈ build(column; separate, by)(as_column)
    end
    # The formulas for `σ` by hand.
    by_hand(σ) =
        build(alone; separate = own)((; intercept, walk_place = (; σ, z)))
    given(separate, σ) =
        build(alone; separate)((; intercept, walk_place = (; σ, z)))
    @test given(one_size, (; intercept = 0.2)) ≈ by_hand(fill(exp(0.2), 4))
    @test given(pooled, last(last(cases))) ≈ by_hand(exp.(0.2 .+ 0.5 .* v))

    # A centred group holds the intercept, and the walk adds to it.
    f = @formula(log(R) ~ 1 + (1 | place) + (walk(day) | place))
    walk_place = (; σ = 0.3, z)
    @test build(f; centred = :place)(
        (; intercept, place = (σ = 0.7, level = 0.4 .+ 0.7 .* v), walk_place)
    ) ≈ build(f)((; intercept, place = (σ = 0.7, z = v), walk_place))
end

@testitem "a series for each group, as a matrix" setup = [OwnWalks] begin
    # A walk for each age in each place, as in a renewal model with groups.
    groups = [
        (; age, place) for place in (:n, :s) for age in (:child, :old)
            if (age, place) != (:old, :s)
    ]
    daily = [(; group..., day) for day in 1:3 for group in groups]
    f = @formula(log(R) ~ 1 + age + (walk(day) | age & place))
    z = [sin(i + 2j) for i in 1:3, j in 1:3]
    θ = (; intercept = 0.2, coef = [-0.4], walk_age_place = (; σ = 0.3, z))
    exact = exp.(0.2 .- 0.4 .* [0, 1, 0] .+ 0.3 .* cumsum(z; dims = 2))
    E = predictor(f, daily; by = (groups, :day))
    @test (@inferred E(θ)) ≈ exact
    shuffled = predictor(
        f, daily[[4, 9, 2, 7, 1, 5, 3, 8, 6]]; levels = daily,
        by = (groups, :day)
    )
    @test shuffled(θ) ≈ exact
end
