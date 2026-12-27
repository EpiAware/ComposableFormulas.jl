@testsnippet Series begin
    using ComposableTimeSeries, StatsModels

    centred(f) = f .- sum(f) / length(f)
    weeks(n) = [(; week) for week in 1:n]
    z = [0.5, -1.2, 0.3, 0.9, -0.4, 1.1]
end

@testitem "each series matches its recursion" setup = [Series] begin
    table = weeks(6)
    σ = 0.7
    walk = cumsum(σ .* z)
    R = effects(@formula(mu ~ 0 + rw(week)), table)
    @test R((; rw_week = (; σ, z))) ≈ centred(walk) rtol = 1.0e-12

    # Partial autocorrelations r give φ₁ = r₁(1 - r₂) and φ₂ = r₂.
    r = [0.6, -0.3]
    y = zeros(8)
    for t in 1:6
        y[t + 2] = r[1] * (1 - r[2]) * y[t + 1] + r[2] * y[t] + σ * z[t]
    end
    R = effects(@formula(mu ~ 0 + ar(week, 2)), table)
    @test R((; ar_week = (; φ = r, σ, z))) ≈ centred(y[3:8]) rtol = 1.0e-12

    # ARIMA(1, 1, 1): noise, moving average, autoregression, then a sum.
    e, change = [0.0; σ .* z], zeros(7)
    for t in 2:7
        change[t] = 0.5 * change[t - 1] + e[t] + 0.4 * e[t - 1]
    end
    R = effects(@formula(mu ~ 0 + arima(week, 1, 1, 1)), table)
    @test R((; arima_week = (; θ = [0.4], σ, φ = [0.5], z))) ≈
        centred(cumsum(change[2:7])) rtol = 1.0e-12

    level, slope = zeros(7), zeros(7)
    for t in 1:6
        slope[t + 1] = slope[t] + 0.2 * σ * z[t]
        level[t + 1] = level[t] + slope[t] + 0.3 * σ * z[t]
    end
    smooth = level[1:6] .+ slope[1:6] .+ σ .* z
    R = effects(@formula(mu ~ 0 + ets(week)), table)
    @test R((; ets_week = (; α = 0.3, β = 0.2, σ, z))) ≈ centred(smooth) rtol =
        1.0e-12
end

@testitem "a curve has the covariance of its kernel" setup = [Series] begin
    using LinearAlgebra

    n, ℓ, σ = 40, 6.0, 1.3
    R = effects(@formula(mu ~ 0 + gp(week)), weeks(n))
    path(j) = R((; gp_week = (; ℓ, σ, β = [i == j ? 1.0 : 0.0 for i in 1:n])))
    A = reduce(hcat, path.(1:n))
    kernel(d) = σ^2 * (1 + sqrt(3) * d / ℓ) * exp(-sqrt(3) * d / ℓ)
    centring = I - fill(1 / n, n, n)
    exact = centring * [kernel(abs(i - j)) for i in 1:n, j in 1:n] * centring
    @test maximum(abs, A * A' - exact) < 0.02 * σ^2
end

@testitem "a series in each group is the same series alone" setup =
    [Series] begin
    n = 6
    table = [(; week, age) for week in 1:n for age in (:child, :adult, :old)]
    draws = [sin(3i + j) for i in 1:3, j in 1:n]
    shared = (
        rw = (; σ = 0.4), ar = (φ = [0.7], σ = 0.4),
        arima = (σ = 0.4, φ = [0.7]), ets = (α = 0.5, β = 0.1, σ = 0.4),
    )
    formulas = (
        rw = (@formula(mu ~ 0 + rw(week, age)), @formula(mu ~ 0 + rw(week))),
        ar = (@formula(mu ~ 0 + ar(week, age)), @formula(mu ~ 0 + ar(week))),
        arima = (
            @formula(mu ~ 0 + arima(week, age, 1, 1, 0)),
            @formula(mu ~ 0 + arima(week, 1, 1, 0)),
        ),
        ets = (@formula(mu ~ 0 + ets(week, age)), @formula(mu ~ 0 + ets(week))),
    )
    for name in keys(formulas)
        f, one = formulas[name]
        R, alone = effects(f, table), effects(one, weeks(n))
        θ = merge(shared[name], (; z = draws))
        values = reshape(R(NamedTuple{(Symbol(name, "_week_age"),)}((θ,))), 3, n)
        for i in 1:3
            θ = merge(shared[name], (; z = draws[i, :]))
            @test values[i, :] ≈ alone(NamedTuple{(Symbol(name, "_week"),)}((θ,)))
        end
    end
    # One group still has a row of its own.
    R = effects(@formula(mu ~ 0 + rw(week, age)), table[1:3:end])
    θ = (; rw_week_age = (σ = 0.4, z = draws[1:1, :]))
    @test R(θ) ≈
        effects(formulas.rw[2], weeks(n))((; rw_week = (σ = 0.4, z = draws[1, :])))
    β = [cos(i * j) for i in 1:3, j in 1:n]
    R = effects(@formula(mu ~ 0 + gp(week, age)), table)
    alone = effects(@formula(mu ~ 0 + gp(week)), weeks(n))
    values = reshape(R((; gp_week_age = (; ℓ = 3.0, σ = 1.0, β))), 3, n)
    @test values[2, :] ≈ alone((; gp_week = (; ℓ = 3.0, σ = 1.0, β = β[2, :])))
end

@testitem "rows can be in any order, repeat and skip a step" setup =
    [Series] begin
    using Dates

    f = @formula(mu ~ 0 + rw(week))
    θ = (; rw_week = (; σ = 1.0, z))
    all_weeks = effects(f, weeks(6))(θ)
    rows = [(; week) for week in (6, 1, 2, 6, 4)]
    @test effects(f, rows)(θ) == all_weeks[[6, 1, 2, 6, 4]]
    # The steps come from `levels`, and the average is over all of them.
    @test effects(f, rows[2:3]; levels = weeks(6))(θ) == all_weeks[1:2]
    @test effects(effects(f, weeks(6)), rows)(θ) == all_weeks[[6, 1, 2, 6, 4]]
    start = Date(2026, 1, 30)
    dates = [(; week = start + Week(i - 1)) for i in (6, 1, 2, 6, 4)]
    @test effects(f, dates)(θ) == all_weeks[[6, 1, 2, 6, 4]]
    halves = [(; week = 0.1 * i) for i in 1:6]
    @test effects(f, halves)(θ) == all_weeks
end

@testitem "a new term is one method" setup = [Series] begin
    using ComposableTimeSeries: SeasonalAR

    function season end
    ComposableFormulas.block(::typeof(season), n, period) =
        SeasonalAR(1, period; noise = true)
    R = effects(@formula(mu ~ 0 + season(week, 3)), weeks(6))
    y = zeros(9)
    for t in 1:6
        y[t + 3] = 0.8 * y[t] + 0.5 * z[t]
    end
    @test R((; season_week = (; Φ = [0.8], σ = 0.5, z))) ≈ centred(y[4:9])
end

@testitem "a series has priors, and can be held fixed" setup = [Series] begin
    using ComposableFormulas: priors
    using Distributions, DistributionsInference
    using DistributionsInference: logdensity, reconstruct_rows, to_logdensity

    table = [(; week, age) for week in 1:4 for age in (:child, :adult)]
    half = truncated(Normal(0, 0.5); lower = 0)
    f = @formula(mu ~ 1 + ar(week, age) + gp(week))
    R = effects(f, table)
    @test priors(R).ar_week_age ==
        (φ = [Uniform(-1, 1)], σ = half, z = fill(Normal(0, 1), 2, 4))
    @test priors(R).gp_week ==
        (ℓ = LogNormal(log(5), 0.5), σ = half, β = fill(Normal(0, 1), 4))

    draws = [sin(i + 2j) for i in 1:2, j in 1:4]
    θ = (
        fixed = [0.3], ar_week_age = (φ = [0.4], σ = 0.2, z = draws),
        gp_week = (ℓ = 3.0, σ = 0.5, β = [0.1, -0.2, 0.3, 0.4]),
    )
    x = vcat(0.3, 0.4, 0.2, vec(draws), 3.0, 0.5, θ.gp_week.β)
    @test (@inferred reconstruct_rows(R, x)) == R(θ)
    y = R(θ) .+ 0.1
    score(mu, y) = sum(logpdf.(Normal.(mu, 0.5), y))
    byhand = logpdf(Normal(), 0.3) + log(1 / 2) + 2 * log(2) +
        logpdf(Normal(0, 0.5), 0.2) + logpdf(Normal(0, 0.5), 0.5) +
        logpdf(LogNormal(log(5), 0.5), 3.0) + sum(logpdf.(Normal(), draws)) +
        sum(logpdf.(Normal(), θ.gp_week.β)) + score(R(θ), y)
    @test logdensity(to_logdensity(R, y; loglik = score), x) ≈ byhand

    held = effects(
        f, table;
        priors = (; ar_week_age = (φ = [0.4], z = draws), gp_week = (; ℓ = 3))
    )
    free = vcat(0.3, 0.2, 0.5, θ.gp_week.β)
    @test (@inferred reconstruct_rows(held, free)) == R(θ)
end

@testitem "errors about series say what to write" setup = [Series] begin
    table = [(; week, age) for week in (1, 2, 4) for age in (:child, :adult)]
    R = effects(@formula(mu ~ 0 + rw(week)), table)
    @test_throws "rw_week = (σ = 1 number, z = [4 numbers])" R((; rw = 1))
    @test_throws "needs a vector" R((; rw_week = (σ = 1.0, z = 1.0)))
    @test_throws "has size 3" R((; rw_week = (σ = 1.0, z = [1.0, 2, 3])))
    @test_throws "from 1 to 4" effects(R, [(; week = 5)])
    @test_throws "`week` is `2.5`" effects(R, [(; week = 2.5)])
    @test_throws "number of settings" effects(@formula(mu ~ arima(week)), table)
    @test_throws "a number or a date" effects(@formula(mu ~ rw(age)), table)
    @test_throws "not evenly spaced" effects(
        @formula(mu ~ rw(week)), [(; week) for week in (1, 3, 6)]
    )
    @test_throws "the column with the time" effects(
        @formula(mu ~ rw(log(week))), table
    )
    @test_throws "`rw(week, age)`" effects(@formula(mu ~ age & rw(week)), table)

    function parts end
    ComposableFormulas.block(::typeof(parts), n) = LocalLevelModel()
    @test_throws "a sum of series" effects(@formula(mu ~ parts(week)), table)

    script = """
    using ComposableFormulas, StatsModels
    try
        effects(@formula(mu ~ rw(week)), [(; week = 1)])
    catch e
        occursin("using ComposableTimeSeries", sprint(showerror, e)) || exit(1)
    end
    """
    flags = `--startup-file=no --project=$(Base.active_project())`
    @test success(pipeline(`$(Base.julia_cmd()) $flags -e $script`; stderr))
end
