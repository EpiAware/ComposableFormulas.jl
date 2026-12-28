@testsnippet Fitting begin
    using ComposableFormulas: effects, priors
    using Distributions, DistributionsInference, StatsModels
    using DistributionsInference: from_inference, logdensity,
        reconstruct_rows, to_logdensity, to_parameters, to_turing, to_wren

    people = [
        (; age, place) for place in 1:8 for age in (:child, :adult, :old)
    ]
    formula = @formula(logit(p) ~ 1 + age + (1 | place))
    truth = (
        fixed = [-3.0, 1.0, 2.5],
        place = (σ = 0.4, z = [-1.2, 0.3, 1.1, -0.2, 0.8, -0.9, 0.1, 0.4]),
    )
    # Deaths among 500 cases in each row. A sampler can try a risk that rounds
    # to 1, which `Binomial` would refuse.
    died(p) = Binomial(500, p; check_args = false)
    score(p, deaths) = sum(logpdf.(died.(p), deaths))
end

@testitem "every parameter has a prior" setup = [Fitting] begin
    half = truncated(Normal(0, 0.5); lower = 0)
    p = effects(formula, people)
    @test priors(p) == (
        fixed = fill(Normal(0, 1), 3),
        place = (σ = half, z = fill(Normal(0, 1), 8)),
    )
    given = [Normal(-3, 1), Normal(0, 2), Normal(0, 2)]
    p = effects(
        formula, people;
        priors = (fixed = given, place = (; σ = Exponential(0.2)))
    )
    @test priors(p).fixed == given
    @test priors(p).place == (σ = Exponential(0.2), z = fill(Normal(0, 1), 8))
    # The same effects for other rows keep their priors.
    @test priors(effects(p, people[1:2])) == priors(p)
    p = effects(formula, people; priors = (; fixed = Normal(0, 2)))
    @test priors(p).fixed == fill(Normal(0, 2), 3)
end

@testitem "the log density is the priors and the likelihood" setup =
    [Fitting] begin
    p = effects(formula, people)
    deaths = [3i for i in 1:24]
    x = vcat(truth.fixed, truth.place.σ, truth.place.z)
    @test (@inferred reconstruct_rows(p, x)) == p(truth)
    @test [row.name for row in parameter_rows(p)] ==
        [:fixed, Symbol("place.σ"), Symbol("place.z")]
    problem = to_logdensity(p, deaths; loglik = score)
    # Twice the normal density above 0 is half of a normal.
    byhand = sum(logpdf.(Normal(), truth.fixed)) +
        log(2) + logpdf(Normal(0, 0.5), truth.place.σ) +
        sum(logpdf.(Normal(), truth.place.z)) + score(p(truth), deaths)
    @test logdensity(problem, x) ≈ byhand rtol = 1.0e-10
end

@testitem "a number holds a parameter fixed" setup = [Fitting] begin
    (; fixed, place) = truth
    x = (fixed = fixed, σ = place.σ, z = place.z)
    for (given, free) in (
            (; place = (; σ = place.σ)) => vcat(x.fixed, x.z),
            (; place = (; z = place.z)) => vcat(x.fixed, x.σ),
            (; fixed) => vcat(x.σ, x.z),
            (fixed = [-3, 1, 2.5], place = (; σ = place.σ)) => x.z,
        )
        p = effects(formula, people; priors = given)
        @test (@inferred reconstruct_rows(p, free)) == p(truth)
        estimated = DistributionsInference.estimated_rows(p)
        @test sum(row -> length(row.value), estimated) == length(free)
    end
end

@testitem "a fit recovers the effects" setup = [Fitting] begin
    using ForwardDiff, StableRNGs, Wren

    p = effects(formula, repeat(people, 4))
    deaths = rand.(StableRNG(1), Binomial.(500, p(truth)))
    chain = Wren.nuts(
        StableRNG(2), to_wren(p, deaths; loglik = score), 500, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    draws = to_parameters(p, chain)
    ages = reduce(hcat, draws.fixed)[2:3, :]
    @test vec(mean(ages; dims = 2)) ≈ truth.fixed[2:3] atol = 0.15
    # The chain also gives the risk in other rows, here one for each group.
    groups = effects(p, people)
    risk = mean(from_inference(groups, chain; each = true))
    @test risk ≈ groups(truth) rtol = 0.1
end

@testitem "Turing scores a formula as `to_logdensity` does" setup =
    [Fitting] begin
    using FlexiChains: FlexiChain
    using Turing: DynamicPPL, NUTS, Turing, VarName, sample

    p = effects(formula, people)
    deaths = [3i for i in 1:24]
    problem = to_logdensity(p, deaths; loglik = score)
    model = to_turing(p, deaths; loglik = score)
    x = vcat(truth.fixed, truth.place.σ, truth.place.z)
    @test DynamicPPL.logjoint(model, (; d = truth)) ≈
        logdensity(problem, x) rtol = 1.0e-10
    chain = sample(
        model, NUTS(), 10; chain_type = FlexiChain{VarName}, progress = false
    )
    @test length.(from_inference(p, chain; each = true)) == fill(24, 10)
end

@testitem "errors about priors say what to write" setup = [Fitting] begin
    given(; kwargs...) =
        priors(effects(formula, people; priors = NamedTuple(kwargs)))
    @test_throws "a prior for `plaec`" given(; plaec = (; σ = Exponential()))
    @test_throws "a named tuple, as in `place = " given(; place = Normal())
    @test_throws "a prior for `place.s`" given(; place = (; s = Exponential()))
    @test_throws "cannot go below 0" given(; place = (; σ = Normal()))
    @test_throws "cannot go below 0" given(; place = (; σ = -1.0))
    @test_throws "needs 3" given(; fixed = [Normal(), Normal()])
    @test_throws "needs 3" given(; fixed = MvNormal([0.0, 0.0], [1.0 0; 0 1]))
    @test_throws "an array of 3 numbers" given(; fixed = 1.0)
    @test_throws "is a named tuple" effects(
        formula, people; priors = Normal()
    )
    # Without Distributions, the error names it.
    script = """
    using ComposableFormulas: ComposableFormulas, effects
    using StatsModels
    R = effects(@formula(log(R) ~ 1), [(; place = 1)])
    try
        ComposableFormulas.priors(R)
    catch e
        occursin("using Distributions", sprint(showerror, e)) || exit(1)
    end
    """
    flags = `--startup-file=no --project=$(Base.active_project())`
    @test success(pipeline(`$(Base.julia_cmd()) $flags -e $script`; stderr))
end

@testitem "a centred group is the same model" setup = [Fitting] begin
    using StableRNGs: StableRNG
    using Statistics: mean, std
    using Turing: DynamicPPL
    using Wren: Wren
    using ForwardDiff: ForwardDiff

    # Place 9 has no rows.
    levels = [(; age, place) for place in 1:9 for age in (:child, :adult, :old)]
    plain = effects(formula, people; levels)
    E = effects(formula, people; levels, centred = :place)
    deaths = rand.(StableRNG(1), died.(effects(formula, people)(truth)))
    density(E) = to_logdensity(E, deaths; loglik = score)
    a, σ, z = truth.fixed[1], truth.place.σ, [truth.place.z; 0.5]
    # The densities differ by the change of variables, `σ` for each place.
    @test logdensity(density(E), [truth.fixed; σ; a .+ σ .* z]) ≈
        logdensity(density(plain), [truth.fixed; σ; z]) - 9 * log(σ)
    @test logdensity(density(E), [truth.fixed; -σ; a .+ σ .* z]) == -Inf

    @test priors(E).place.level === nothing
    held = effects(
        formula, people; levels, centred = :place,
        priors = (; place = (; level = a .+ σ .* z))
    )
    # Levels held fixed still say something about `σ` and the intercept.
    @test logdensity(density(held), [truth.fixed; σ]) ≈
        logdensity(density(E), [truth.fixed; σ; a .+ σ .* z])
    @test_throws "has the prior `Normal(intercept, σ)`" priors(
        effects(
            formula, people; centred = :place,
            priors = (; place = (; level = Normal()))
        )
    )

    fit(E) = Wren.nuts(
        StableRNG(2), to_wren(E, deaths; loglik = score), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    chain = fit(E)
    found = to_parameters(E, chain)
    level = reduce(hcat, found[Symbol("place.level")])
    intercept = first.(found.fixed)
    spread = found[Symbol("place.σ")]
    @test all(abs.(mean(level[1:8, :]; dims = 2) .- (a .+ σ .* z[1:8])) .< 0.4)
    # The level of place 9 comes from the prior.
    unseen = (level[9, :] .- intercept) ./ spread
    @test abs(mean(unseen)) < 0.15
    @test abs(std(unseen) - 1) < 0.15
    rows = from_inference(effects(E, levels), chain; each = true)
    @test length(rows) == 2000 && length(first(rows)) == 27
    @test mean(rows)[1:24] ≈ mean(from_inference(E, chain; each = true))

    θ = (fixed = truth.fixed, place = (; σ, level = a .+ σ .* z))
    @test DynamicPPL.logjoint(
        to_turing(E, deaths; loglik = score), (; d = θ)
    ) ≈ logdensity(density(E), [truth.fixed; σ; a .+ σ .* z]) rtol = 1.0e-10
end

@testitem "some places centred is the same model" setup = [Fitting] begin
    using ComposableFormulas: ComposableFormulas
    using DistributionsInference: estimated_rows, to_parameter_distribution
    using StableRNGs: StableRNG
    using Statistics: mean, std
    using Turing: DynamicPPL
    using Wren: Wren

    # Places 1 to 4 have 6 rows, 5 to 8 have 3, and 9 has none.
    levels = [(; age, place) for place in 1:9 for age in (:child, :adult, :old)]
    table = [people; people[1:12]]
    make(; keywords...) = effects(formula, table; levels, keywords...)
    plain, all_centred = make(), make(; centred = :place)
    z = [truth.place.z; 0.5]
    (; fixed), σ = truth, truth.place.σ
    level = fixed[1] .+ σ .* z
    deaths = rand.(StableRNG(1), died.(plain((; fixed, place = (; σ, z)))))
    density(E, x) = logdensity(to_logdensity(E, deaths; loglik = score), x)
    expected = density(plain, [fixed; σ; z])
    @test density(all_centred, [fixed; σ; level]) ≈ expected - 9 * log(σ)

    rules = (
        [2, 9] => [2, 9], (3,) => [3], >=(6) => 1:4, >=(1) => 1:8,
        >=(100) => Int[], >=(0) => 1:9, (n -> n == 3) => 5:8,
    )
    for (rule, which) in rules
        E = make(; centred = (; place = rule))
        others = setdiff(1:9, which)
        x = [fixed; σ; level[which]; z[others]]
        @test density(E, x) ≈ expected - length(which) * log(σ)
        # Calls do not depend on what is centred.
        θ = (; fixed, place = (; σ, level))
        @test (@inferred E(θ)) ≈ all_centred(θ)
        @test coefnames(E) == coefnames(all_centred)
        names = [row.name for row in estimated_rows(E)]
        @test (Symbol("place.level") in names) == !isempty(which)
        @test (Symbol("place.z") in names) == !isempty(others)
    end

    E = make(; centred = (; place = >=(6)))
    @test endswith(sprint(show, E), "; centred = (; place = >=(6)))")
    fit(E) = Wren.nuts(
        StableRNG(2), to_wren(E, deaths; loglik = score), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    chain, reference = fit(E), fit(all_centred)
    found = to_parameters(E, chain)
    same = to_parameters(all_centred, reference)
    @test keys(found) == keys(same)
    name = Symbol("place.level")
    @test all(
        abs.(mean(found[name]) .- mean(same[name])) .< 0.25 .* std(same[name])
    )
    # The levels read back are those behind the fitted values.
    rows = from_inference(effects(E, levels), chain; each = true)
    @test ComposableFormulas.logit.(rows[7][1:3:27]) ≈
        found[name][7]
    θ = (; fixed, place = (; σ, level = level[1:4], z = z[5:9]))
    @test DynamicPPL.logjoint(
        to_turing(E, deaths; loglik = score), (; d = θ)
    ) ≈ density(E, [fixed; σ; level[1:4]; z[5:9]]) rtol = 1.0e-10
    @test_throws "centred in part" to_parameter_distribution(E, chain)

    # With `σ` fixed, and one draw for each column.
    held = make(; centred = (; place = [2, 9]), priors = (; place = (; σ)))
    draws = [fixed; level[[2, 9]]; z[[1; 3:8]];;]
    @test to_parameters(held, draws)[name][1] ≈ level

    @test_throws "names `12`, which is not a value of `place`" make(;
        centred = (; place = [1, 12])
    )
    @test_throws "says which of its values" make(; centred = (; place = 50))
    @test_throws "only one group" make(;
        centred = (; place = [1], age = [:child])
    )
end
