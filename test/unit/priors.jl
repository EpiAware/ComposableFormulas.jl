@testsnippet Fitting begin
    using ComposableFormulas: effects, priors
    using Distributions, InferenceAdapters, StatsModels
    using InferenceAdapters: from_inference, logdensity,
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
        estimated = InferenceAdapters.estimated_rows(p)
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
    using InferenceAdapters: estimated_rows, to_parameter_distribution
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

@testitem "uncorrelated covariates are the same model" setup = [Fitting] begin
    using ComposableFormulas: ComposableFormulas
    using InferenceAdapters: InferenceAdapters, estimated_rows,
        to_parameter_distribution
    using LinearAlgebra: Diagonal, I, logabsdet
    using StableRNGs: StableRNG
    using Statistics: cor, mean, std
    using Turing: DynamicPPL
    using Wren: Wren

    # Two temperatures that are nearly the same, both far from 0.
    rng = StableRNG(1)
    warm = 20 .+ 3 .* randn(rng, 60)
    table = [
        (;
            inside = warm[i], outside = warm[i] + 0.3 * randn(rng),
            age = (:child, :adult)[mod1(i, 2)], place = mod1(i, 5),
        ) for i in 1:60
    ]
    formula = @formula(
        y ~ 1 + inside + age + outside + inside & outside + (1 | place)
    )
    prior = (; fixed = Normal(0, 2))
    make(; keywords...) = effects(formula, table; priors = prior, keywords...)
    score(m, y) = sum(logpdf.(Normal.(m, 1), y))
    truth = (
        fixed = [1.0, 0.3, 0.5, -0.2, 0.0],
        place = (σ = 0.6, z = [0.2, -1.0, 0.5, 0.1, 0.8]),
    )
    y = make()(truth) .+ randn(rng, 60)
    problem(E) = to_logdensity(E, y; loglik = score)
    rows(x, E) = InferenceAdapters.reconstruct_rows(E, x)
    together(θ) = reduce(vcat, [vec(collect(only(v))) for v in values(θ)])

    for centred in (nothing, :place, (; place = [2, 4]))
        E, plain = make(; centred, qr = true), make(; centred)
        # Two sets of numbers differ by as much as those of the plain form.
        n = 5 + 1 + 5
        x = [0.1 .* randn(rng, 5); 0.7; 0.1 .* randn(rng, 5)]
        θ = to_parameters(E, reshape(x, n, 1))
        spread(x) = together(to_parameters(E, reshape(x, n, 1)))
        slopes = reduce(
            hcat, (
                (spread(x .+ d) .- spread(x .- d)) ./ 2.0e-4
                    for d in eachcol(1.0e-4 * Diagonal(ones(n)))
            )
        )
        level = get(θ, Symbol("place.level"), nothing)
        reference = level === nothing ? plain : make(; centred = :place)
        @test logdensity(problem(E), x) ≈
            logdensity(problem(reference), spread(x)) +
            first(logabsdet(slopes)) rtol = 1.0e-7
        @test only(θ.fixed) != x[1:5]
        # The covariates that a fit works on have no correlation.
        columns = map((2, 4, 5)) do j
            rows([[i == j for i in 1:5]; 1.0e-9; zeros(5)], E)
        end
        @test all(
            abs(cor(columns[i], columns[j])) < 1.0e-6
                for i in 1:3 for j in 1:3 if i != j
        )
        @test all(c -> abs(mean(c)) < 1.0e-6, columns)
        @test all(c -> isapprox(std(c), 1; atol = 0.02), columns)
        # Calls, names and priors are those of the plain form.
        @test coefnames(E) == coefnames(plain)
        @test priors(E) == priors(plain)
    end

    E = make(; qr = true)
    @test (@inferred E(truth)) == make()(truth)
    @test endswith(sprint(show, E), "; qr = true)")
    @test first(estimated_rows(E)).name == :fixed_rotated

    # Rows with other averages use what the fit worked on, and not their own.
    new = [
        (; inside = 5.0 + i, outside = 40.0, age = :adult, place = 3)
            for i in 1:4
    ]
    x = [0.3, -0.2, 0.1, 0.4, 0.2, 0.7, 0.1, 0.2, 0.3, 0.4, 0.5]
    there = effects(E, new)
    β = only(to_parameters(E, reshape(x, :, 1)).fixed)
    expected = [
        β[1] + β[2] * t.inside + β[3] + β[4] * t.outside +
            β[5] * t.inside * t.outside + 0.7 * 0.3 for t in new
    ]
    @test rows(x, there) ≈ expected
    @test rows(x, effects(E, new[2])) ≈ expected[2]
    @test endswith(sprint(show, there), "; qr = true)")

    # A fit agrees with the plain one, and with a group centred too.
    fit(E) = Wren.nuts(
        StableRNG(3), to_wren(E, y; loglik = score), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    small = @formula(y ~ 1 + inside + age + outside + (1 | place))
    build(; keywords...) = effects(small, table; priors = prior, keywords...)
    reference = to_parameters(build(), fit(build())).fixed
    for E in (build(; qr = true), build(; qr = true, centred = :place))
        found = to_parameters(E, fit(E)).fixed
        @test all(abs.(mean(found) .- mean(reference)) .< 0.3 .* std(reference))
        @test all(0.8 .< std(found) ./ std(reference) .< 1.25)
    end
    θ = (; fixed_rotated = x[1:5], place = (σ = x[6], z = x[7:11]))
    @test DynamicPPL.logjoint(
        to_turing(E, y; loglik = score), (; d = θ)
    ) ≈ logdensity(problem(E), x)
    @test_throws "does not support `qr`" to_parameter_distribution(E, fit(E))

    # A joint prior is as right as one for each coefficient.
    joint = make(; qr = true, priors = (; fixed = MvNormal(zeros(5), 4 * I(5))))
    @test logdensity(problem(joint), x) ≈ logdensity(problem(E), x)
end

@testitem "errors for uncorrelated covariates" setup = [Fitting] begin
    using LinearAlgebra: I

    table = [
        (; a = i, b = i^2, c = 2i, d = 1.0, place)
            for i in 1:6 for place in 1:2
    ]
    make(f; keywords...) = effects(f, table; qr = true, keywords...)
    f = @formula(y ~ 1 + a + b)
    @test_throws "formula has 1" make(@formula(y ~ 1 + a + (1 | place)))
    @test_throws "formula has 0" make(@formula(y ~ 1 + (1 | place)))
    @test_throws "`c` follows from" make(@formula(y ~ 1 + a + b + c))
    @test_throws "`d` follows from" make(@formula(y ~ 1 + a + d))
    @test_throws "`b` follows from" effects(f, table[[1, 3]]; qr = true)
    @test_throws "`true` or `false`" effects(f, table; qr = :yes)
    @test_throws "Leave out `qr`" make(f; priors = (; fixed = [1.0, 2.0, 3.0]))
    # Without an intercept a column can be constant.
    @test make(@formula(y ~ 0 + a + d))((; fixed = [1.0, 2.0])) ==
        [t.a + 2.0 for t in table]

    limited = [Normal(), truncated(Normal(); lower = 0), Normal()]
    for (prior, message) in (
            limited => "the one for `a` has some",
            Exponential(1) => "the one for `(Intercept)` has some",
            MvLogNormal(zeros(3), 1.0 * I(3)) => "the one has some",
        )
        E = make(f; priors = (; fixed = prior))
        @test_throws message to_logdensity(E, zeros(12); loglik = score)
    end
end

@testitem "single coefficients can be held" setup = [Fitting] begin
    using InferenceAdapters: estimated_rows, reconstruct_rows
    using LinearAlgebra: I, logabsdet
    using StableRNGs: StableRNG
    using Wren: Wren

    rng = StableRNG(1)
    days = (:mon, :tue, :sun)
    table = [
        (;
            a = 5 + randn(rng), b = 3 + randn(rng), c = randn(rng),
            day = days[mod1(i, 3)], place = mod1(i, 5),
        ) for i in 1:60
    ]
    y = randn(rng, 60)
    f = @formula(y ~ 1 + a + day + b + c + (1 | place))
    score(m, y) = sum(logpdf.(Normal.(m, 1), y))
    names = ["(Intercept)", "a", "day: tue", "day: sun", "b", "c"]
    normal = Normal(0, 1)
    given = (
        ["day: sun" => 0] => [normal, normal, normal, 0, normal, normal],
        ("b" => 2) => [normal, normal, normal, normal, 2, normal],
        ["c" => Normal(0, 0.5), "a" => 0.3] =>
            [normal, 0.3, normal, normal, normal, Normal(0, 0.5)],
        ["(Intercept)" => 1, "b" => nothing] =>
            [1, normal, normal, normal, normal, normal],
    )
    for (fixed, all_priors) in given, qr in (false, true),
            centred in (nothing, :place, (; place = [1, 3]))

        E = effects(f, table; priors = (; fixed), qr, centred)
        @test coefnames(E).fixed == names
        @test priors(E).fixed == all_priors
        # The same as one prior for each, in order.
        in_order = effects(
            f, table; priors = (; fixed = all_priors), qr, centred
        )
        x = [0.1 .* randn(rng, 5); 0.7; 0.1 .* randn(rng, 5)]
        density(E) = logdensity(to_logdensity(E, y; loglik = score), x)
        @test density(E) == density(in_order)

        # The log density by hand, at the parameters that `x` gives.
        read(x) = map(only, to_parameters(E, reshape(x, :, 1)))
        θ = read(x)
        u = centred === nothing ? Symbol("place.z") : Symbol("place.level")
        is_free = .!isa.(all_priors, Real)
        @test θ.fixed[.!is_free] == all_priors[.!is_free]
        intercept, β = θ.fixed[1], θ.fixed
        level = centred === nothing ? intercept .+ 0.7 .* θ[u] : θ[u]
        mu = [
            level[t.place] + β[2] * t.a + β[3] * (t.day == :tue) +
                β[4] * (t.day == :sun) + β[5] * t.b + β[6] * t.c for t in table
        ]
        @test reconstruct_rows(E, x) ≈ mu
        by_hand = score(mu, y) + sum(logpdf.(all_priors[is_free], β[is_free])) +
            logpdf(truncated(Normal(0, 0.5); lower = 0), 0.7) + sum(
            logpdf.(centred === nothing ? normal : Normal(intercept, 0.7), θ[u])
        )
        free(x) = (θ = read(x); [θ.fixed[is_free]; θ[Symbol("place.σ")]; θ[u]])
        change = reduce(
            hcat, (free(x .+ d) .- free(x .- d)) ./ 2.0e-4
                for d in eachcol(1.0e-4 * Matrix(1.0I, 11, 11))
        )
        @test density(E) ≈ by_hand + first(logabsdet(change)) rtol = 1.0e-7
    end

    # A fit, and another table.
    E = effects(f, table; priors = (; fixed = ["day: sun" => 0.25]))
    @test first(estimated_rows(E)).name == :fixed_estimated
    chain = Wren.nuts(
        StableRNG(3), to_wren(E, y; loglik = score), 200, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    found = to_parameters(E, chain)
    @test all(β -> β[4] == 0.25, found.fixed)
    @test length(from_inference(effects(E, table[1:2]), chain; each = true)) ==
        length(found.fixed)
    # Every one held is `fixed` held as a whole.
    every = effects(f, table; priors = (; fixed = names .=> 1:6))
    @test priors(every).fixed == 1:6
    @test first(estimated_rows(every)).name == Symbol("place.σ")

    build(fixed; keywords...) =
        effects(f, table; priors = (; fixed), keywords...)
    @test_throws "`day: sat`, and the formula has `(Intercept)`" build(
        ["day: sat" => 0]
    )
    @test_throws "`a` has two priors" build(["a" => 0, "a" => normal])
    @test_throws "all given by name" build(["a" => 0, normal])
    @test_throws "has to be a distribution" priors(build(["a" => "0"]))
    @test_throws "has size 2" priors(build([0, normal]))
    @test_throws "formula has 1 to estimate" build(
        ["a" => 0, "b" => 0]; qr = true
    )
    limited = truncated(Normal(); lower = 0)
    @test_throws "the one for `b` has some" to_logdensity(
        build(["a" => 0, "b" => limited]; qr = true), y; loglik = score
    )
end

@testitem "a regression has a maximum likelihood fit" setup = [Fitting] begin
    using InferenceAdapters: estimated_rows, model_priors
    using ForwardDiff: ForwardDiff
    using StableRNGs: StableRNG

    rng = StableRNG(1)
    table = [
        (; a = 5 + randn(rng), b = randn(rng), age = (:x, :y)[mod1(i, 2)])
            for i in 1:40
    ]
    X = reduce(vcat, [1 t.a (t.age == :y) t.b] for t in table)
    y = X * [1.0, 0.5, -2.0, 0.3] .+ randn(rng, 40)
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    f = @formula(mu ~ 1 + a + age + b)
    # The likelihood is quadratic, so one step from anywhere is the best fit.
    function best(E, y, loglik; steps = 1)
        prob = to_logdensity(E, y; loglik, priors = false)
        x = zeros(sum(length(r.value) for r in estimated_rows(E)))
        g(x) = logdensity(prob, x)
        for _ in 1:steps
            x -= ForwardDiff.hessian(g, x) \ ForwardDiff.gradient(g, x)
        end
        return only(to_parameters(E, reshape(x, :, 1)).fixed)
    end
    E = effects(f, table)
    @test model_priors(E) == Symbol[]
    @test best(E, y, normal) ≈ X \ y
    # The priors have no part in it, whichever way the fit works.
    strong = (; fixed = Normal(3, 0.1))
    @test best(effects(f, table; priors = strong), y, normal) ≈ X \ y
    @test best(effects(f, table; qr = true), y, normal) ≈ X \ y
    held = effects(f, table; priors = (; fixed = ["a" => 0.4]))
    @test best(held, y, normal)[[1, 3, 4]] ≈
        X[:, [1, 3, 4]] \ (y .- 0.4 .* X[:, 2])
    limited = (; fixed = truncated(Normal(); lower = 0))
    @test best(effects(f, table; priors = limited), y, normal) ≈ X \ y

    # With a rate for each age, the best one is the average count.
    counts = rand.(rng, Poisson.([t.age == :x ? 3 : 8 for t in table]))
    poisson(r, y) = sum(logpdf.(Poisson.(r), y))
    rates = effects(@formula(log(r) ~ 0 + age), table)
    average = [
        sum(counts[i] for i in 1:40 if table[i].age == age) / 20
            for age in (:x, :y)
    ]
    @test exp.(best(rates, counts, poisson; steps = 30)) ≈ average
end

@testitem "groups need their priors" setup = [Fitting, OwnWalks] begin
    using InferenceAdapters: model_priors

    y = zeros(9)
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    function needs(formula, names; keywords...)
        E = effects(formula, table; levels, keywords...)
        @test model_priors(E) == Symbol.(names)
        isempty(names) && return
        @test_throws ["part of the model", last(names)] to_logdensity(
            E, y; loglik = normal, priors = false
        )
    end
    f = @formula(mu ~ 1 + size + day + (1 | place))
    needs(f, ["place.z"])
    needs(f, ["place.level"]; centred = :place)
    needs(f, ["place.level", "place.z"]; centred = (; place = [:n]))
    needs(f, ["place.z"]; qr = true)
    needs(f, ["place.level_rotated"]; qr = true, centred = :place)
    needs(
        f, ["place.level_rotated", "place.z"];
        qr = true, centred = (; place = [:n])
    )
    # The effects of the places can be held, and then `σ` has a best value.
    needs(f, []; priors = (; place = (; z = [0.1, 0.2, 0.3, 0.4])))
    needs(f, ["place.z"]; priors = (; place = (; σ = 0.3)))
    needs(
        @formula(mu ~ (day | place) + (1 | region)), ["day_place.z", "region.z"]
    )

    # A series, with a formula for its `σ`.
    walks = @formula(mu ~ 1 + (walk(day) | place))
    needs(walks, ["walk_place.z"])
    pooled = @formula(log(σ) ~ 1 + region + (1 | place))
    needs(
        walks, ["walk_place.σ.place.z", "walk_place.z"];
        separate = (; walk_place = (; σ = pooled))
    )
    needs(@formula(mu ~ 1 + bend(size)), [])

    # A term has to say so itself if it has an array.
    struct Steps end
    struct StepsTerm{Said}
        said::Said
    end
    (::Steps)(x, said) = x
    said = Ref{Any}(nothing)
    ComposableFormulas.read_term(::Steps, columns, data, known) =
        StepsTerm(said[])
    ComposableFormulas.parameters(::StepsTerm) =
        (scale = Parameter(; lower = 0), height = Parameter(3))
    ComposableFormulas.at_rows(::StepsTerm, data) = Int.(data.day)
    ComposableFormulas.row_effects(day::Vector{Int}, θ) =
        θ.scale .* θ.height[day]
    ComposableFormulas.model_priors(s::StepsTerm) = s.said
    steps = Steps()
    f = @formula(mu ~ 1 + steps(day))
    unsaid = ["`steps` does not say", "`height`", "StepsTerm"]
    @test_throws unsaid to_logdensity(
        effects(f, table), y; loglik = normal, priors = false
    )
    # A fit with priors does not ask.
    @test to_logdensity(effects(f, table), y; loglik = normal) isa Any
    said[] = (:heigth,)
    @test_throws ["`heigth`", "`scale`, `height`"] model_priors(
        effects(f, table)
    )
    said[] = (:height,)
    needs(f, ["steps.height"])
    said[] = ()
    needs(f, [])
end

@testitem "one prior for several numbers stays one" setup = [Fitting] begin
    using InferenceAdapters: parameter_rows

    table = [(; a = i, b = i^2, place) for i in 1.0:6.0 for place in 1:2]
    f = @formula(mu ~ 1 + a + b + (1 | place))
    laws(; keywords...) = [
        r.name => r.prior
            for r in parameter_rows(effects(f, table; keywords...))
    ]
    given(fixed) = last(first(laws(; priors = (; fixed))))
    half = truncated(Normal(0, 0.5); lower = 0)
    t = TDist(3)
    @test laws() == [
        :fixed => Normal(0, 1), Symbol("place.σ") => half,
        Symbol("place.z") => Normal(0, 1),
    ]
    @test given(t) === t
    # The same if every one is left to the default, or all but those held.
    @test given(["a" => nothing]) === Normal(0, 1)
    @test given(["a" => 0.5]) === Normal(0, 1)
    @test given([0.5, nothing, nothing]) === Normal(0, 1)
    # Priors given one by one are not compared.
    @test given([t, t, t]) isa Distribution{Multivariate}
    @test given(["a" => t]) isa Distribution{Multivariate}
    mixed = laws(; centred = (; place = [1]))
    @test last(mixed) == (Symbol("place.z") => Normal(0, 1))

    # Every form has the same log density, also when `qr` moves the prior.
    y = zeros(12)
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    x = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    for qr in (false, true), prior in (Normal(0, 2), t)
        one, several = map((prior, fill(prior, 3))) do fixed
            E = effects(f, table; priors = (; fixed), qr)
            logdensity(to_logdensity(E, y; loglik = normal), x)
        end
        @test one ≈ several
    end
end

@testitem "a fit can be the prior of the next" setup = [Fitting] begin
    using InferenceAdapters: parameter_names, to_parameter_distribution
    using StableRNGs: StableRNG
    using Statistics: mean, std
    using Turing: Turing
    using Wren: Wren

    # Two halves of the data, one after the other, and both at once.
    fit(E, y, loglik = score) = Wren.nuts(
        StableRNG(3), to_wren(E, y; loglik), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    at_once(p, both) = sum(half -> score(p, half), both)
    function in_turn(E, halves)
        law = to_parameter_distribution(E, fit(E, halves[1]))
        next = with_priors(E, law)
        return law, to_parameters(next, fit(next, halves[2]))
    end
    f = @formula(logit(p) ~ 1 + age)
    risk = effects(f, people)((; truth.fixed))
    halves = [rand.(StableRNG(i), died.(risk)) for i in 1:2]
    held = (; fixed = ["age: adult" => 1])
    for (priors, name) in ((;) => :fixed, held => :fixed_estimated)
        E = effects(f, people; priors)
        law, found = in_turn(E, halves)
        @test parameter_names(law) == [name]
        both = to_parameters(E, fit(E, halves, at_once))
        @test all(abs.(mean(found.fixed) .- mean(both.fixed)) .< 0.01)
        @test std(found.fixed) ≈ std(both.fixed) rtol = 0.1
        # One half alone is less sure.
        alone = to_parameters(E, fit(E, halves[2]))
        @test std(last.(found.fixed)) < 0.85 * std(last.(alone.fixed))
    end

    # With groups the normal law is only near, so this checks the centre alone.
    R = effects(formula, people)
    halves = [rand.(StableRNG(i), died.(R(truth))) for i in 1:2]
    law, found = in_turn(R, halves)
    @test parameter_names(law) == [:fixed, Symbol("place.σ"), Symbol("place.z")]
    both = to_parameters(R, fit(R, halves, at_once))
    spread = std(both.fixed)
    @test all(abs.(mean(found.fixed) .- mean(both.fixed)) .< spread)

    # A fit that worked on other numbers cannot be passed on.
    square = [(; a = i, b = i^2) for i in 1:5]
    @test_throws "does not support `qr`" to_parameter_distribution(
        effects(@formula(y ~ 1 + a + b), square; qr = true), zeros(3, 2)
    )
    E = effects(formula, people; centred = :place)
    law = to_parameter_distribution(E, fit(E, halves[1]))
    @test_throws "no prior of its own" with_priors(E, law)
end

@testitem "a fit is only the prior of the same parameters" setup =
    [Fitting] begin
    using InferenceAdapters: parameter_rows, to_parameter_distribution
    using StableRNGs: StableRNG
    using Turing: Turing

    f = @formula(logit(p) ~ 1 + age + week + age & week + (1 | place))
    table = [
        (; age, week, place) for age in ("child", "adult", "old")
            for week in 1:2 for place in ("n", "s")
    ]
    function law(E)
        n = sum(length(row.value) for row in parameter_rows(E))
        return to_parameter_distribution(E, abs.(randn(StableRNG(1), n, 50)))
    end
    refused(message, from, to) =
        @test_throws message with_priors(to, law(from))
    E = effects(f, table)
    fixed, σ, z = parameter_rows(E)
    @test fixed.labels == [
        "(Intercept)", "age: adult (against age: child)",
        "age: old (against age: child)", "week",
        "age: adult & week (against age: child)",
        "age: old & week (against age: child)",
    ]
    @test σ.labels === nothing
    @test z.labels == ["n", "s"]
    # Other rows are the same parameters.
    @test with_priors(effects(E, table[1:2]), law(E)) isa Any
    # The other places first.
    refused("values are for n, s, and", E, effects(f, table[[2; 1; 3:12]]))
    # `age: adult` would have the same name, and another meaning.
    two(age) = effects(@formula(y ~ 1 + age), [(; age), (; age = "adult")])
    @test coefnames(two("child")) == coefnames(two("old"))
    refused("against age: child", two("child"), two("old"))
    refused(
        "values are for (Intercept), week",
        effects(@formula(y ~ 1 + week), table),
        effects(@formula(y ~ 1 + log(week)), table)
    )
    # Those that are left when some are held, and centred in part.
    row(E, i) = parameter_rows(E)[i].labels
    held = effects(f, table; priors = (; fixed = ["week" => 0]))
    @test row(held, 1) == fixed.labels[[1, 2, 3, 5, 6]]
    mixed = effects(f, table; centred = (; place = ["s"]))
    @test row(mixed, 3) == ["s"]
    @test row(mixed, 4) == ["n"]
    every = effects(@formula(y ~ 0 + age), table)
    @test row(every, 1) == ["age: child", "age: adult", "age: old"]
end

@testitem "parameters are read through other priors" setup = [Fitting] begin
    table = [(; a = i, b = i^2, place) for i in 1.0:6.0 for place in 1:2]
    f = @formula(y ~ 1 + a + b + (1 | place))
    E = effects(f, table; qr = true, centred = (; place = [1]))
    x = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    whole = to_parameters(E, reshape(x, :, 1))
    @test keys(whole) == (:fixed, Symbol("place.σ"), Symbol("place.level"))
    # Held through `with_priors`, `σ` keeps its value and is not reported.
    w = with_priors(E, Symbol("place.σ") => nothing)
    σ = median(truncated(Normal(0, 0.5); lower = 0))
    part = to_parameters(w, reshape(x[[1:3; 5:6]], :, 1))
    @test keys(part) == (:fixed, Symbol("place.level"))
    @test part.fixed ≈ whole.fixed
    same = to_parameters(E, reshape([x[1:3]; σ; x[5:6]], :, 1))
    @test part[Symbol("place.level")] ≈ same[Symbol("place.level")]
end
