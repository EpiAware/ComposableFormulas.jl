@testsnippet Fitting begin
    using ComposableFormulas: predictor
    using Distributions, InferenceAdapters, StatsModels
    using InferenceAdapters: @uncertain, Level, from_inference, logdensity,
        named_rows, priors, reconstruct_rows, to_logdensity, to_parameters,
        to_turing, to_wren, uncertain

    people = [
        (; age, place) for place in 1:8 for age in (:child, :adult, :old)
    ]
    formula = @formula(logit(p) ~ 1 + age + (1 | place))
    truth = (
        intercept = -3.0, coef = [1.0, 2.5],
        place = (σ = 0.4, z = [-1.2, 0.3, 1.1, -0.2, 0.8, -0.9, 0.1, 0.4]),
    )
    coefs = [truth.intercept; truth.coef]
    # The prior or number that each parameter has.
    settings(E) = Dict(row.name => row.prior for row in named_rows(E))
    # One for each coefficient, with the intercept first.
    function of_each_coef(E)
        found = settings(E)
        slopes = found[:coef]
        n = length(coefnames(E).coef)
        return [
            found[:intercept];
            slopes isa AbstractArray ? slopes : fill(slopes, n)
        ]
    end
    # Deaths among 500 cases in each row. A sampler can try a risk that rounds
    # to 1, which `Binomial` would refuse.
    died(p) = Binomial(500, p; check_args = false)
    score(p, deaths) = sum(logpdf.(died.(p), deaths))
end

@testitem "every parameter has a prior" setup = [Fitting] begin
    p = predictor(formula, people)
    shown(E) = sprint(show, MIME("text/plain"), priors(E))
    @test shown(p) == """
        intercept ~ Normal(0.0, 1.0)    # default
        age[:adult] ~ Normal(0.0, 1.0)    # default
        age[:old] ~ Normal(0.0, 1.0)    # default
        place.σ ~ truncated(Normal(0.0, 0.5), 0.0, nothing)    # default"""
    p = @uncertain p begin
        coef ~ Normal(0, 2)
        intercept ~ Normal(-3, 1)
        age[:old] ~ Normal(0, 0.5)
        place.σ ~ Exponential(0.2)
    end
    @test shown(p) == """
        intercept ~ Normal(-3.0, 1.0)
        age[:adult] ~ Normal(0.0, 2.0)
        age[:old] ~ Normal(0.0, 0.5)
        place.σ ~ Exponential(0.2)"""
    # They do not show unless asked for, and other rows keep them.
    @test sprint(show, p) == sprint(show, predictor(formula, people))
    few = predictor(p, people[1:2])
    @test shown(few) == shown(p)
    # A default that is chosen is no longer marked.
    chosen = uncertain(predictor(formula, people), :intercept => Normal(0, 1))
    @test startswith(shown(chosen), "intercept ~ Normal(0.0, 1.0)\n")
end

@testitem "predictors built alike are alike" setup = [Fitting] begin
    shown(x) = sprint(show, MIME("text/plain"), x)
    a, b = predictor(formula, people), predictor(formula, people)
    changed = map((a, b)) do E
        @uncertain E begin
            age[:old] ~ Normal(0, 0.5)
            place.σ = 0.2
        end
    end
    for (x, y) in ((a, b), changed)
        @test shown(x) == shown(y)
        @test shown(priors(x)) == shown(priors(y))
        @test coefnames(x) == coefnames(y)
        @test x(truth) == y(truth)
        @test predictor(x, people[3])(truth) == predictor(y, people[3])(truth)
    end
    # Changing a copy leaves the first as it was.
    @test shown(priors(a)) == shown(priors(predictor(formula, people)))
    @test shown(priors(a)) != shown(priors(first(changed)))
end

@testitem "coefficients have the names of the formula" setup = [Fitting] begin
    using Dates: Date
    using InferenceAdapters: value_paths

    table = [
        (; age, sex, on = Date(2026, 12, day), x = sin(day), year)
            for day in 1:3 for year in (2020, 2021) for sex in ("f", "m")
            for age in ("child", "adult", "old")
    ]
    names(E) = [e.path[1] for e in getfield(priors(E), :entries)]
    # A date prints with its module unless that is loaded.
    reads(E) = [replace(string(name), "Dates." => "") for name in names(E)]
    E = predictor(
        @formula(
            y ~ 1 + age * sex + x + log(1 + year) + x^2 + (x > 0) + on + x & age
        ), table
    )
    @test reads(E) == [
        "intercept", "age[\"adult\"]", "age[\"old\"]", "sex[\"m\"]", "x",
        "log(1 + year)", "x ^ 2", "x > 0", "on[Date(\"2026-12-02\")]",
        "on[Date(\"2026-12-03\")]", "age[\"adult\"] & sex[\"m\"]",
        "age[\"old\"] & sex[\"m\"]", "x & age[\"adult\"]",
        "x & age[\"old\"]",
    ]
    # Each sets the coefficient that `coefnames` has in the same place.
    others = 1:length(coefnames(E).coef)
    old, when = "old", Date(2026, 12, 3)
    for (changed, where) in (
            @uncertain(
                E, begin
                    age[old] = 9
                end
            ) => ["age: old"],
            @uncertain(
                E, begin
                    age = 9
                end
            ) => ["age: adult", "age: old"],
            @uncertain(
                E, begin
                    on[when] = 9
                end
            ) => ["on: 2026-12-03"],
            @uncertain(
                E, begin
                    x = 9
                end
            ) => ["x"],
            @uncertain(
                E, begin
                    x^2 = 9
                end
            ) => ["x ^ 2"],
            @uncertain(
                E, begin
                    x > 0 = 9
                end
            ) => ["x > 0"],
            @uncertain(
                E, begin
                    log(1 + year) = 9
                end
            ) => ["log(1 + year)"],
            @uncertain(
                E, begin
                    sex & age["old"] = 9
                end
            ) =>
                ["age: old & sex: m"],
            @uncertain(
                E, begin
                    age & x = 9
                end
            ) =>
                ["x & age: adult", "x & age: old"],
            @uncertain(
                E, begin
                    coef = 9
                end
            ) => coefnames(E).coef,
        )
        held = [i for i in others if of_each_coef(changed)[i + 1] == 9]
        @test coefnames(E).coef[held] == where
    end
    # Every coefficient of a formula, in the order of `coefnames`.
    text(x) = string(x)
    text(x::InferenceAdapters.Level) = "$(x.name): $(x.level)"
    text(x::InferenceAdapters.Cell) = join(map(text, x.parts), " & ")
    for f in (
            @formula(y ~ 0 + age + sex), @formula(y ~ 1 + age & sex),
            @formula(y ~ 1 + age * sex * x), @formula(y ~ 0 + sex & on & age),
            @formula(y ~ 1 + age & log(1 + year) & sex),
        )
        E = predictor(f, table)
        row = last(filter(row -> row.name === :coef, named_rows(E)))
        @test [text(only(path)) for path in value_paths(E, row)] ==
            coefnames(E).coef
    end
end

@testitem "the log density is the priors and the likelihood" setup =
    [Fitting] begin
    p = predictor(formula, people)
    deaths = [3i for i in 1:24]
    x = vcat(coefs, truth.place.σ, truth.place.z)
    @test (@inferred reconstruct_rows(p, x)) == p(truth)
    @test [row.name for row in parameter_rows(p)] ==
        [:intercept, :coef, Symbol("place.σ"), Symbol("place.z")]
    problem = to_logdensity(p, deaths; loglik = score)
    # Twice the normal density above 0 is half of a normal.
    byhand = sum(logpdf.(Normal(), coefs)) +
        log(2) + logpdf(Normal(0, 0.5), truth.place.σ) +
        sum(logpdf.(Normal(), truth.place.z)) + score(p(truth), deaths)
    @test logdensity(problem, x) ≈ byhand rtol = 1.0e-10
end

@testitem "a number holds a parameter fixed" setup = [Fitting] begin
    (; intercept, coef, place) = truth
    (; σ, z) = place
    slopes = [Level(:age, :adult) => coef[1], Level(:age, :old) => coef[2]]
    for (given, free) in (
            [(:place, :σ) => σ] => [coefs; z],
            [:intercept => intercept] => [coef; σ; z],
            slopes => [intercept; σ; z],
            [slopes[2]] => [intercept; coef[1]; σ; z],
            [:intercept => intercept; slopes] => [σ; z],
            [:intercept => -3; slopes; (:place, :σ) => σ] => z,
        )
        p = uncertain(predictor(formula, people), given...)
        @test (@inferred reconstruct_rows(p, free)) == p(truth)
        estimated = InferenceAdapters.estimated_rows(p)
        @test sum(row -> length(row.value), estimated) == length(free)
    end
end

@testitem "a fit recovers the effects" setup = [Fitting] begin
    using ForwardDiff, StableRNGs, Wren

    p = predictor(formula, repeat(people, 4))
    deaths = rand.(StableRNG(1), Binomial.(500, p(truth)))
    chain = Wren.nuts(
        StableRNG(2), to_wren(p, deaths; loglik = score), 500, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    draws = to_parameters(p, chain)
    ages = reduce(hcat, draws.coef)
    @test vec(mean(ages; dims = 2)) ≈ truth.coef atol = 0.15
    # The chain also gives the risk in other rows, here one for each group.
    groups = predictor(p, people)
    risk = mean(from_inference(groups, chain; each = true))
    @test risk ≈ groups(truth) rtol = 0.1
end

@testitem "Turing scores a formula as `to_logdensity` does" setup =
    [Fitting] begin
    using FlexiChains: FlexiChain
    using Turing: DynamicPPL, NUTS, Turing, VarName, sample

    p = predictor(formula, people)
    deaths = [3i for i in 1:24]
    problem = to_logdensity(p, deaths; loglik = score)
    model = to_turing(p, deaths; loglik = score)
    x = vcat(coefs, truth.place.σ, truth.place.z)
    @test DynamicPPL.logjoint(model, (; d = truth)) ≈
        logdensity(problem, x) rtol = 1.0e-10
    chain = sample(
        model, NUTS(), 10; chain_type = FlexiChain{VarName}, progress = false
    )
    @test length.(from_inference(p, chain; each = true)) == fill(24, 10)
end

@testitem "errors about priors say what to write" setup = [Fitting] begin
    E = predictor(formula, people)
    given(line...) = uncertain(E, line...)
    @test_throws "no `plaec.σ`" given((:plaec, :σ) => Exponential())
    @test_throws "`place` is a term with parameters" given(:place => Normal())
    @test_throws "no `place.s`" given((:place, :s) => Exponential())
    @test_throws "cannot go below 0" given(:place => (; σ = Normal()))
    @test_throws "`place.σ` cannot be -1.0" given((:place, :σ) => -1.0)
    @test_throws "part of the model" given((:place, :z) => Normal())
    @test InferenceAdapters.path_hint(E, (:place, :z)) ==
        "Set `place.σ` instead. "
    @test_throws "a distribution of a number" given(:coef => "0")
    @test_throws "`age[:child]`. The other values of `age` are" given(
        Level(:age, :child) => Normal()
    )
    @test_throws "`age` has `child`, `adult`, `old`" given(
        Level(:age, :teen) => Normal()
    )
    week = predictor(@formula(y ~ 1 + week), [(; week) for week in 1:3])
    @test_throws "`week` is a number, with one coefficient" uncertain(
        week, (:week, 3) => Normal()
    )
    region(place) = place > 4 ? :up : :down
    inner = predictor(
        formula, [(; row..., region = region(row.place)) for row in people];
        separate = (; place = (; σ = @formula(log(σ) ~ 1 + region)))
    )
    @test_throws "The other values of `region`" uncertain(
        inner, (:place, :σ, Level(:region, :down)) => Normal()
    )
    @test_throws "no `place.σ`" uncertain(inner, (:place, :σ) => Exponential())
end

@testitem "a centred group is the same model" setup = [Fitting] begin
    using StableRNGs: StableRNG
    using Statistics: mean, std
    using Turing: DynamicPPL
    using Wren: Wren
    using ForwardDiff: ForwardDiff

    # Place 9 has no rows.
    levels = [(; age, place) for place in 1:9 for age in (:child, :adult, :old)]
    plain = predictor(formula, people; levels)
    E = predictor(formula, people; levels, centred = :place)
    deaths = rand.(StableRNG(1), died.(predictor(formula, people)(truth)))
    density(E) = to_logdensity(E, deaths; loglik = score)
    a, σ, z = truth.intercept, truth.place.σ, [truth.place.z; 0.5]
    # The densities differ by the change of variables, `σ` for each place.
    @test logdensity(density(E), [coefs; σ; a .+ σ .* z]) ≈
        logdensity(density(plain), [coefs; σ; z]) - 9 * log(σ)
    @test logdensity(density(E), [coefs; -σ; a .+ σ .* z]) == -Inf

    # The levels have the prior `Normal(intercept, σ)`, and are not a choice.
    @test settings(E)[Symbol("place.level")] === nothing
    @test_throws "part of the model" uncertain(E, (:place, :level) => Normal())

    fit(E) = Wren.nuts(
        StableRNG(2), to_wren(E, deaths; loglik = score), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    chain = fit(E)
    found = to_parameters(E, chain)
    level = reduce(hcat, found[Symbol("place.level")])
    intercept = found.intercept
    spread = found[Symbol("place.σ")]
    @test all(abs.(mean(level[1:8, :]; dims = 2) .- (a .+ σ .* z[1:8])) .< 0.4)
    # The level of place 9 comes from the prior.
    unseen = (level[9, :] .- intercept) ./ spread
    @test abs(mean(unseen)) < 0.15
    @test abs(std(unseen) - 1) < 0.15
    rows = from_inference(predictor(E, levels), chain; each = true)
    @test length(rows) == 2000 && length(first(rows)) == 27
    @test mean(rows)[1:24] ≈ mean(from_inference(E, chain; each = true))

    θ = (; truth.intercept, truth.coef, place = (; σ, level = a .+ σ .* z))
    @test DynamicPPL.logjoint(
        to_turing(E, deaths; loglik = score), (; d = θ)
    ) ≈ logdensity(density(E), [coefs; σ; a .+ σ .* z]) rtol = 1.0e-10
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
    make(; keywords...) = predictor(formula, table; levels, keywords...)
    plain, all_centred = make(), make(; centred = :place)
    z = [truth.place.z; 0.5]
    (; intercept, coef), σ = truth, truth.place.σ
    level = intercept .+ σ .* z
    risk = plain((; intercept, coef, place = (; σ, z)))
    deaths = rand.(StableRNG(1), died.(risk))
    density(E, x) = logdensity(to_logdensity(E, deaths; loglik = score), x)
    expected = density(plain, [coefs; σ; z])
    @test density(all_centred, [coefs; σ; level]) ≈ expected - 9 * log(σ)

    rules = (
        [2, 9] => [2, 9], (3,) => [3], >=(6) => 1:4, >=(1) => 1:8,
        >=(100) => Int[], >=(0) => 1:9, (n -> n == 3) => 5:8,
    )
    for (rule, which) in rules
        E = make(; centred = (; place = rule))
        others = setdiff(1:9, which)
        x = [coefs; σ; level[which]; z[others]]
        @test density(E, x) ≈ expected - length(which) * log(σ)
        # Calls do not depend on what is centred.
        θ = (; intercept, coef, place = (; σ, level))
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
    rows = from_inference(predictor(E, levels), chain; each = true)
    @test ComposableFormulas.logit.(rows[7][1:3:27]) ≈
        found[name][7]
    θ = (; intercept, coef, place = (; σ, level = level[1:4], z = z[5:9]))
    @test DynamicPPL.logjoint(
        to_turing(E, deaths; loglik = score), (; d = θ)
    ) ≈ density(E, [coefs; σ; level[1:4]; z[5:9]]) rtol = 1.0e-10
    # The result is only the prior of a formula with the same places centred.
    law = to_parameter_distribution(E, chain)
    @test uncertain(E, law) isa Any
    @test_throws "values are for 1, 2, 3, 4, and" uncertain(
        make(; centred = (; place = [1, 2, 3])), law
    )
    @test_throws "values are for" uncertain(
        make(; centred = (; place = [6, 7, 8, 9])), law
    )
    @test_throws "place.level" uncertain(plain, law)

    # With `σ` fixed, and one draw for each column.
    held = uncertain(
        make(; centred = (; place = [2, 9])); place = (; σ)
    )
    draws = [coefs; level[[2, 9]]; z[[1; 3:8]];;]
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
    prior = (:intercept => Normal(0, 2), :coef => Normal(0, 2))
    make(; keywords...) =
        uncertain(predictor(formula, table; keywords...), prior...)
    score(m, y) = sum(logpdf.(Normal.(m, 1), y))
    truth = (
        intercept = 1.0, coef = [0.3, 0.5, -0.2, 0.0],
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
        @test [θ.intercept; only(θ.coef)] != x[1:5]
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
        @test sprint(show, MIME("text/plain"), priors(E)) ==
            sprint(show, MIME("text/plain"), priors(plain))
    end

    E = make(; qr = true)
    @test (@inferred E(truth)) == make()(truth)
    @test endswith(sprint(show, E), "; qr = true)")
    @test first(estimated_rows(E)).name == :coef_rotated

    # Rows with other averages use what the fit worked on, and not their own.
    new = [
        (; inside = 5.0 + i, outside = 40.0, age = :adult, place = 3)
            for i in 1:4
    ]
    x = [0.3, -0.2, 0.1, 0.4, 0.2, 0.7, 0.1, 0.2, 0.3, 0.4, 0.5]
    there = predictor(E, new)
    read = to_parameters(E, reshape(x, :, 1))
    β = [read.intercept; only(read.coef)]
    expected = [
        β[1] + β[2] * t.inside + β[3] + β[4] * t.outside +
            β[5] * t.inside * t.outside + 0.7 * 0.3 for t in new
    ]
    @test rows(x, there) ≈ expected
    @test rows(x, predictor(E, new[2])) ≈ expected[2]
    @test endswith(sprint(show, there), "; qr = true)")

    # A fit agrees with the plain one, and with a group centred too.
    fit(E) = Wren.nuts(
        StableRNG(3), to_wren(E, y; loglik = score), 2000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    small = @formula(y ~ 1 + inside + age + outside + (1 | place))
    build(; keywords...) =
        uncertain(predictor(small, table; keywords...), prior...)
    reference = to_parameters(build(), fit(build())).coef
    for E in (build(; qr = true), build(; qr = true, centred = :place))
        found = to_parameters(E, fit(E)).coef
        @test all(abs.(mean(found) .- mean(reference)) .< 0.3 .* std(reference))
        @test all(0.8 .< std(found) ./ std(reference) .< 1.25)
    end
    θ = (; coef_rotated = x[1:5], place = (σ = x[6], z = x[7:11]))
    @test DynamicPPL.logjoint(
        to_turing(E, y; loglik = score), (; d = θ)
    ) ≈ logdensity(problem(E), x)
    @test_throws "`qr`, whose numbers" to_parameter_distribution(E, fit(E))
end

@testitem "errors for uncorrelated covariates" setup = [Fitting] begin
    using LinearAlgebra: I

    table = [
        (; a = i, b = i^2, c = 2i, d = 1.0, place)
            for i in 1:6 for place in 1:2
    ]
    make(f; keywords...) = predictor(f, table; qr = true, keywords...)
    f = @formula(y ~ 1 + a + b)
    @test_throws "formula has 1" make(@formula(y ~ 1 + a + (1 | place)))
    @test_throws "formula has 0" make(@formula(y ~ 1 + (1 | place)))
    @test_throws "`c` follows from" make(@formula(y ~ 1 + a + b + c))
    @test_throws "`d` follows from" make(@formula(y ~ 1 + a + d))
    @test_throws "`b` follows from" predictor(f, table[[1, 3]]; qr = true)
    @test_throws "`true` or `false`" predictor(f, table; qr = :yes)
    @test_throws "formula has 0" uncertain(make(f); coef = 1)
    # Without an intercept a column can be constant.
    @test make(@formula(y ~ 0 + a + d))((; coef = [1.0, 2.0])) ==
        [t.a + 2.0 for t in table]

    low = truncated(Normal(); lower = 0)
    for (name, message) in (
            :a => "the one for `a` has some", :coef => "the one for `a` has",
            :intercept => "the one for `intercept` has some",
        )
        E = uncertain(make(f), name => low)
        @test_throws message to_logdensity(E, zeros(12); loglik = score)
    end
    # Other priors use the averages of the first table, also for new rows.
    held = uncertain(make(f), :intercept => 1)
    few = predictor(make(f), table[1:2])
    x = [0.1, 0.2]
    @test reconstruct_rows(uncertain(few; intercept = 1), x) ≈
        reconstruct_rows(held, x)[1:2]
end

@testitem "single coefficients can be held" setup = [Fitting] begin
    using ForwardDiff: ForwardDiff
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
    names = ["a", "day: tue", "day: sun", "b", "c"]
    normal = Normal(0, 1)
    given = (
        [Level(:day, :sun) => 0] =>
            [normal, normal, normal, 0, normal, normal],
        [:b => 2] => [normal, normal, normal, normal, 2, normal],
        [:c => Normal(0, 0.5), :a => 0.3] =>
            [normal, 0.3, normal, normal, normal, Normal(0, 0.5)],
        [:intercept => 1] =>
            [1, normal, normal, normal, normal, normal],
        [:intercept => 1, :b => 2] =>
            [1, normal, normal, normal, 2, normal],
    )
    for (own, all_priors) in given, qr in (false, true),
            centred in (nothing, :place, (; place = [1, 3]))

        E = uncertain(predictor(f, table; qr, centred), own...)
        @test coefnames(E).coef == names
        @test of_each_coef(E) == all_priors
        n = count(!isa(p, Real) for p in all_priors) + 6
        x = [0.1 .* randn(rng, n - 6); 0.7; 0.1 .* randn(rng, 5)]
        density(E) = logdensity(to_logdensity(E, y; loglik = score), x)

        # The log density by hand, at the parameters that `x` gives.
        read(x) = map(only, to_parameters(E, reshape(x, :, 1)))
        θ = read(x)
        u = centred === nothing ? Symbol("place.z") : Symbol("place.level")
        is_free = .!isa.(all_priors, Real)
        # An intercept that is held is not in the draws, as for `σ`.
        @test haskey(θ, :intercept) == is_free[1]
        β = [get(θ, :intercept, 1); θ.coef]
        intercept = β[1]
        @test β[.!is_free] == all_priors[.!is_free]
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
        free(x) = (
            θ = read(x); β = [get(θ, :intercept, 1); θ.coef];
            [β[is_free]; θ[Symbol("place.σ")]; θ[u]]
        )
        change = reduce(
            hcat, (free(x .+ d) .- free(x .- d)) ./ 2.0e-4
                for d in eachcol(1.0e-4 * Matrix(1.0I, n, n))
        )
        @test density(E) ≈ by_hand + first(logabsdet(change)) rtol = 1.0e-7
    end

    # A fit, and another table.
    E = uncertain(predictor(f, table), Level(:day, :sun) => 0.25)
    @test first(estimated_rows(E)).name == :intercept
    @test length(estimated_rows(E)[2].value) == 4
    chain = Wren.nuts(
        StableRNG(3), to_wren(E, y; loglik = score), 200, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    found = to_parameters(E, chain)
    @test all(β -> β[3] == 0.25, found.coef)
    rows = from_inference(predictor(E, table[1:2]), chain; each = true)
    @test length(rows) == length(found.coef)
    # Every one held is `coef` held as a whole.
    every = uncertain(predictor(f, table); coef = 2)
    @test settings(every)[:coef] == fill(2, 5)
    @test [row.name for row in estimated_rows(every)] ==
        [:intercept, Symbol("place.σ"), Symbol("place.z")]

    @test_throws "formula has 1 to estimate" uncertain(
        predictor(f, table; qr = true); a = 0, b = 0
    )
    limited = truncated(Normal(); lower = 0)
    @test_throws "the one for `b` has some" to_logdensity(
        uncertain(predictor(f, table; qr = true), :b => limited; a = 0), y;
        loglik = score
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
        return together(map(only, to_parameters(E, reshape(x, :, 1))))
    end
    together(θ) = reduce(vcat, values(θ))
    E = predictor(f, table)
    @test model_priors(E) == Symbol[]
    @test best(E, y, normal) ≈ X \ y
    # The priors have no part in it, whichever way the fit works.
    strong = (:intercept => Normal(3, 0.1), :coef => Normal(3, 0.1))
    @test best(uncertain(predictor(f, table), strong...), y, normal) ≈ X \ y
    @test best(predictor(f, table; qr = true), y, normal) ≈ X \ y
    held = uncertain(predictor(f, table); a = 0.4)
    @test best(held, y, normal)[[1, 3, 4]] ≈
        X[:, [1, 3, 4]] \ (y .- 0.4 .* X[:, 2])
    limited = :coef => truncated(Normal(); lower = 0)
    @test best(uncertain(predictor(f, table), limited), y, normal) ≈ X \ y

    # With a rate for each age, the best one is the average count.
    counts = rand.(rng, Poisson.([t.age == :x ? 3 : 8 for t in table]))
    poisson(r, y) = sum(logpdf.(Poisson.(r), y))
    rates = predictor(@formula(log(r) ~ 0 + age), table)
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
    function needs(formula, names, known...; keywords...)
        E = predictor(formula, table; levels, keywords...)
        isempty(known) || (E = uncertain(E, known...))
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
    needs(f, ["place.z"], (:place, :σ) => 0.3)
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
        predictor(f, table), y; loglik = normal, priors = false
    )
    # A fit with priors does not ask.
    @test to_logdensity(predictor(f, table), y; loglik = normal) isa Any
    said[] = (:heigth,)
    @test_throws ["`heigth`", "`scale`, `height`"] model_priors(
        predictor(f, table)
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
    laws(E) = [r.name => r.prior for r in parameter_rows(E)]
    laws(; keywords...) = laws(predictor(f, table; keywords...))
    given(lines...) = last(laws(uncertain(predictor(f, table), lines...))[2])
    half = truncated(Normal(0, 0.5); lower = 0)
    t = TDist(3)
    @test laws() == [
        :intercept => Normal(0, 1), :coef => Normal(0, 1),
        Symbol("place.σ") => half,
        Symbol("place.z") => Normal(0, 1),
    ]
    @test given(:coef => t) === t
    @test given(:a => t, :b => t) === t
    # The same for those that are left when some are held.
    @test given(:a => 0.5) === Normal(0, 1)
    @test given(:coef => t, :a => 0.5) === t
    @test given(:a => t) == [t, Normal(0, 1)]
    # The log density with a prior of another type for each, by hand.
    low = truncated(Normal(); lower = 0)
    E = uncertain(
        predictor(@formula(mu ~ 1 + a + b), table),
        :intercept => t, :a => Laplace(0, 2), :b => low
    )
    flat(m, y) = 0.0
    for (b, inside) in ((0.3, true), (-0.3, false))
        x = [0.1, -0.2, b]
        byhand = sum(logpdf.([t, Laplace(0, 2), low], x))
        @test isfinite(byhand) == inside
        @test logdensity(to_logdensity(E, zeros(12); loglik = flat), x) ≈
            byhand
    end
    mixed = laws(; centred = (; place = [1]))
    @test last(mixed) == (Symbol("place.z") => Normal(0, 1))

    # Every form has the same log density, also when `qr` moves the prior.
    y = zeros(12)
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    x = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    density(E) = logdensity(to_logdensity(E, y; loglik = normal), x)
    for qr in (false, true), prior in (Normal(0, 2), t)
        E = predictor(f, table; qr)
        near = uncertain(E, :a => prior, :b => 1.0 * prior)
        @test density(uncertain(E, :coef => prior)) ≈ density(near)
    end
end

@testitem "several coefficients can share a prior" setup = [Fitting] begin
    table = [
        (; age, week, x = sin(week), place) for week in 1:4 for place in 1:3
            for age in (:child, :adult)
    ]
    f = @formula(mu ~ 1 + age + week + x + (1 | place))
    E = predictor(f, table)
    y = zeros(length(table))
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    density(E, x) = logdensity(to_logdensity(E, y; loglik = normal), x)
    law = MvNormal([0.1, 0.2], [1.0 0.5; 0.5 2.0])
    x = 0.1 .+ 0.03 .* (1:8)
    # In place of the two `Normal(0, 1)` that they had.
    swapped(x, at) = logpdf(law, x[at]) - sum(logpdf.(Normal(), x[at]))
    slopes = @uncertain E begin
        (week, x) ~ law
    end
    @test density(slopes, x) ≈ density(E, x) + swapped(x, 3:4)
    other = @uncertain E begin
        (intercept, x) ~ law
    end
    @test density(other, x) ≈ density(E, x) + swapped(x, [1, 4])
    # With another of the coefficients held, before or after.
    held = uncertain(E, Level(:age, :adult) => 0.3)
    after = @uncertain slopes begin
        age[:adult] = 0.3
    end
    before = @uncertain held begin
        (week, x) ~ law
    end
    less = x[1:7]
    for both in (before, after)
        @test density(both, less) ≈ density(held, less) + swapped(less, 2:3)
    end
    @test_throws "`coef` cannot be part of a joint prior" uncertain(
        predictor(f, table; qr = true), [:week, :x] => law
    )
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
        next = uncertain(E, law)
        return law, to_parameters(next, fit(next, halves[2]))
    end
    f = @formula(logit(p) ~ 1 + age)
    risk = predictor(f, people)((; truth.intercept, truth.coef))
    halves = [rand.(StableRNG(i), died.(risk)) for i in 1:2]
    plain = predictor(f, people)
    for E in (plain, uncertain(plain, Level(:age, :adult) => 1))
        law, found = in_turn(E, halves)
        @test parameter_names(law) == [:intercept, :coef]
        both = to_parameters(E, fit(E, halves, at_once))
        @test all(abs.(mean(found.coef) .- mean(both.coef)) .< 0.01)
        @test std(found.coef) ≈ std(both.coef) rtol = 0.1
        # One half alone is less sure.
        alone = to_parameters(E, fit(E, halves[2]))
        @test std(last.(found.coef)) < 0.85 * std(last.(alone.coef))
    end

    # With groups the normal law is only near, so this checks the centre alone.
    R = predictor(formula, people)
    halves = [rand.(StableRNG(i), died.(R(truth))) for i in 1:2]
    law, found = in_turn(R, halves)
    @test parameter_names(law) ==
        [:intercept, :coef, Symbol("place.σ"), Symbol("place.z")]
    both = to_parameters(R, fit(R, halves, at_once))
    spread = std(both.coef)
    @test all(abs.(mean(found.coef) .- mean(both.coef)) .< spread)

    # A fit that worked on other numbers cannot be passed on.
    square = [(; a = i, b = i^2) for i in 1:5]
    @test_throws "does not support `qr`" to_parameter_distribution(
        predictor(@formula(y ~ 1 + a + b), square; qr = true), zeros(3, 2)
    )
    # It is close when the places are centred, for `σ` as well.
    E = predictor(formula, people; centred = :place)
    law, found = in_turn(E, halves)
    both = to_parameters(E, fit(E, halves, at_once))
    for name in (:intercept, Symbol("place.σ"))
        spread = std(both[name])
        @test abs(mean(found[name]) - mean(both[name])) < 0.25 * spread
        @test std(found[name]) ≈ spread rtol = 0.25
    end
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
        @test_throws message uncertain(to, law(from))
    E = predictor(f, table)
    _, coef, σ, z = parameter_rows(E)
    @test coef.labels == [
        "age: adult (against age: child)",
        "age: old (against age: child)", "week",
        "age: adult & week (against age: child)",
        "age: old & week (against age: child)",
    ]
    @test σ.labels === nothing
    @test z.labels == ["n", "s"]
    # Other rows are the same parameters.
    @test uncertain(predictor(E, table[1:2]), law(E)) isa Any
    # The other places first.
    refused("values are for n, s, and", E, predictor(f, table[[2; 1; 3:12]]))
    # `age: adult` would have the same name, and another meaning.
    two(age) = predictor(@formula(y ~ 1 + age), [(; age), (; age = "adult")])
    @test coefnames(two("child")) == coefnames(two("old"))
    refused("against age: child", two("child"), two("old"))
    refused(
        "values are for week, and",
        predictor(@formula(y ~ 1 + week), table),
        predictor(@formula(y ~ 1 + log(week)), table)
    )
    # Those that are left when some are held, and centred in part.
    row(E, i) = parameter_rows(E)[i].labels
    held = uncertain(predictor(f, table); week = 0)
    @test row(held, 2) == coef.labels[[1, 2, 4, 5]]
    mixed = predictor(f, table; centred = (; place = ["s"]))
    @test row(mixed, 4) == ["s"]
    @test row(mixed, 5) == ["n"]
    every = predictor(@formula(y ~ 0 + age), table)
    @test row(every, 1) == ["age: child", "age: adult", "age: old"]
end

@testitem "parameters are read through other priors" setup = [Fitting] begin
    table = [(; a = i, b = i^2, place) for i in 1.0:6.0 for place in 1:2]
    f = @formula(y ~ 1 + a + b + (1 | place))
    E = predictor(f, table; qr = true, centred = (; place = [1]))
    x = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    whole = to_parameters(E, reshape(x, :, 1))
    @test keys(whole) ==
        (:intercept, :coef, Symbol("place.σ"), Symbol("place.level"))
    # A `σ` that is held is not reported.
    σ = 0.7
    w = uncertain(E; place = (; σ))
    part = to_parameters(w, reshape(x[[1:3; 5:6]], :, 1))
    @test keys(part) == (:intercept, :coef, Symbol("place.level"))
    @test part.coef ≈ whole.coef
    same = to_parameters(E, reshape([x[1:3]; σ; x[5:6]], :, 1))
    @test part[Symbol("place.level")] ≈ same[Symbol("place.level")]
end

# A term whose parameter has one prior for the whole array: the share of a total
# on each day of a cycle, or on each day and in each phase of it.
@testsnippet WholeArrayPriors begin
    using ComposableFormulas: ComposableFormulas, Parameter, predictor
    using Distributions, StatsModels
    using InferenceAdapters: estimated_rows, logdensity, parameter_rows, priors,
        to_logdensity, to_wren, uncertain, @uncertain

    struct Shares{P}
        prior::P
    end
    struct SharesTerm{P}
        prior::P
        column::Symbol
    end
    ComposableFormulas.read_term(s::Shares, columns, data, known) =
        SharesTerm(s.prior, only(columns))
    ComposableFormulas.parameters(s::SharesTerm) = (
        total = Parameter(; lower = 0),
        share = Parameter(
            size(s.prior)...; lower = 0, upper = 1, s.prior
        ),
    )
    ComposableFormulas.model_priors(::SharesTerm) = ()
    ComposableFormulas.at_rows(s::SharesTerm, data) =
        mod1.(data[s.column], length(s.prior))
    ComposableFormulas.row_effects(at::Vector{Int}, θ) =
        θ.total .* θ.share[at]

    days = [(; day) for day in 1:12]
    y = [0.1 * day for day in 1:12]
    normal(m, y) = sum(logpdf.(Normal.(m, 1), y))
    density(E, x) = logdensity(to_logdensity(E, y; loglik = normal), x)
    first_law = Dirichlet([1.0, 2.0, 3.0])
    second_law = Dirichlet([4.0, 1.0, 1.0])
end

@testitem "one prior for a whole array" setup = [WholeArrayPriors] begin
    half = truncated(Normal(0, 0.5); lower = 0)
    shares = [0.2, 0.3, 0.5]
    # A vector, a matrix, and a matrix whose columns have different priors.
    for (law, share) in (
            first_law => shares,
            product_distribution(first_law, first_law) => [shares shares],
            product_distribution(first_law, second_law) =>
                [shares reverse(shares)],
        )
        cycle = Shares(law)
        E = predictor(@formula(mu ~ 1 + cycle(day)), days)
        θ = (intercept = 0.4, cycle = (; total = 0.7, share))
        x = [0.4; 0.7; vec(share)]
        @test density(E, x) ≈ normal(E(θ), y) + logpdf(Normal(), 0.4) +
            logpdf(half, 0.7) + logpdf(law, share)
        # Elsewhere a share below 0 has no density.
        @test density(E, [0.4; 0.7; -shares; vec(share)[4:end]]) == -Inf

        name = Symbol("cycle.share")
        row = only(filter(r -> r.name === name, parameter_rows(E)))
        @test row.prior === law
        @test row.value ≈ mean(law)
        @test size(row.value) == size(law)
        # It is one line of the priors, and not one for each number.
        text = split(sprint(show, MIME("text/plain"), priors(E)), "\n")
        @test length(text) == 3
        @test text[3] == "cycle.share ~ $law    # default"
    end
end

@testitem "fitting with one for a whole array" setup = [WholeArrayPriors] begin
    using ForwardDiff: ForwardDiff
    using InferenceAdapters: to_parameters
    using StableRNGs: StableRNG
    using Statistics: mean
    using Wren: Wren

    cycle = Shares(product_distribution(first_law, second_law))
    long = [(; day) for day in 1:600]
    E = predictor(@formula(mu ~ 0 + cycle(day)), long)
    share = [0.2 0.6; 0.3 0.3; 0.5 0.1]
    rng = StableRNG(1)
    counts = 2 .* share[mod1.(1:600, 6)] .+ 0.1 .* randn(rng, 600)
    near(m, y) = sum(logpdf.(Normal.(m, 0.1), y))
    chain = Wren.nuts(
        rng, to_wren(E, counts; loglik = near), 1000, 1;
        adtype = Wren.AutoForwardDiff(), progress = false
    )
    draws = vec(to_parameters(E, chain)[Symbol("cycle.share")])
    @test size(first(draws)) == (3, 2)
    @test all(draw -> all(isapprox.(sum(draw; dims = 1), 1)), draws)
    @test mean(draws) ≈ share atol = 0.02
end

@testitem "changing the prior of a whole array" setup = [WholeArrayPriors] begin
    cycle = Shares(first_law)
    E = predictor(@formula(mu ~ 1 + cycle(day)), days)
    x = [0.4, 0.7, 0.2, 0.3, 0.5]
    changed = @uncertain E begin
        cycle.share ~ second_law
    end
    @test density(changed, x) ≈ density(E, x) - logpdf(first_law, x[3:5]) +
        logpdf(second_law, x[3:5])
    @test !occursin(
        "share ~ $second_law    # default",
        sprint(show, MIME("text/plain"), priors(changed))
    )
    # Another change leaves it as it is.
    both = @uncertain changed begin
        cycle.total = 0.7
    end
    @test density(both, x[[1; 3:5]]) ≈
        density(changed, x) - logpdf(truncated(Normal(0, 0.5); lower = 0), 0.7)

    known = @uncertain E begin
        cycle.share = [0.2, 0.3, 0.5]
    end
    @test density(known, x[1:2]) ≈ density(E, x) - logpdf(first_law, x[3:5])
    @test [row.name for row in estimated_rows(known)] ==
        [:intercept, Symbol("cycle.total")]

    # A joint prior of other parameters beside it.
    law = MvNormal([0.0, 0.0], [1.0 0.5; 0.5 1.0])
    steps = [(; day, a = sin(day), b = cos(day)) for day in 1:12]
    F = predictor(@formula(mu ~ 1 + a + b + cycle(day)), steps)
    joint = uncertain(F, [:a, :b] => law)
    z = [0.4, 0.1, 0.2, 0.7, 0.2, 0.3, 0.5]
    @test density(joint, z) ≈ density(F, z) - sum(logpdf.(Normal(), z[2:3])) +
        logpdf(law, z[2:3])

    share = (:cycle, :share)
    @test_throws "`cycle.share` is 3 numbers with one prior" uncertain(
        E, share => Dirichlet(ones(4))
    )
    @test_throws "is 3 numbers with one prior" uncertain(E, share => Beta(1, 1))
    @test_throws "`cycle.share` cannot go below 0 or above 1" uncertain(
        E, share => MvNormal(zeros(3), [1.0 0 0; 0 1 0; 0 0 1])
    )
    @test_throws "cannot go below 0 or above 1" uncertain(
        E, share => [0.2, -0.3, 0.5]
    )
    @test_throws "size (4,) is for numbers of size (3,)" Parameter(
        4; prior = first_law
    )
end

@testitem "the range of a prior of a whole array" begin
    using ComposableFormulas: Parameter, _is_inside, _start
    using Distributions

    covariance = [1.0 0.2; 0.2 1.0]
    # The law, the range of the parameter, and whether the law stays in it.
    for (law, lower, upper, inside) in (
            (Dirichlet(ones(3)), 0, 1, true),
            (MvNormal(covariance), 0, Inf, false),
            (MvNormal(covariance), -Inf, Inf, true),
            (MvLogNormal(covariance), 0, Inf, true),
            (MvLogNormal(covariance), 0, 1, false),
            (product_distribution([Gamma(2, 1), Normal()]), 0, Inf, false),
            (LKJ(3, 1.0), -1, 1, true),
        )
        p = Parameter(size(law)...; lower, upper, prior = law)
        @test _is_inside(p, law) == inside
    end
    # One without a mean starts in the range.
    law = MvTDist(1, zeros(2), covariance)
    @test all(>(0), _start(Parameter(2; lower = 0, prior = law), law))
end
