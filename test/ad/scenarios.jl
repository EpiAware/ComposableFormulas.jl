# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g. `julia
# test/ad/runtests.jl enzyme_reverse`). Harness wiring lives in the managed
# `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. This starter seed covers every backend the kit knows about; add
# or trim backends and categories to match the package afterwards.

@testitem "ForwardDiff gradients (marginal)" tags = [:ad, :forwarddiff] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("ForwardDiff")
    @test FreshProcess.gradient_is_right("AutoForwardDiff()")
    @test FreshProcess.part_is_right("AutoForwardDiff()")
end

@testitem "ReverseDiff (tape) gradients (marginal)" tags = [:ad, :reversediff] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("ReverseDiff (tape)")
    @test FreshProcess.gradient_is_right("AutoReverseDiff()")
    @test FreshProcess.part_is_right("AutoReverseDiff()")
end

@testitem "ReverseDiff (compiled) gradients (marginal)" tags = [:ad, :reversediff_compiled] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("ReverseDiff (compiled)")
    @test FreshProcess.gradient_is_right("AutoReverseDiff(; compile = true)")
    @test FreshProcess.part_is_right("AutoReverseDiff(; compile = true)")
end

@testitem "Enzyme forward gradients (marginal)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("Enzyme forward")
    @test FreshProcess.gradient_is_right("AutoEnzyme(; mode = Enzyme.Forward)")
    @test FreshProcess.part_is_right("AutoEnzyme(; mode = Enzyme.Forward)")
    @test FreshProcess.part_is_right_with_runtime_activity("Forward")
end

@testitem "Enzyme reverse gradients (marginal)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("Enzyme reverse")
    @test FreshProcess.gradient_is_right("AutoEnzyme(; mode = Enzyme.Reverse)")
    @test FreshProcess.part_is_right("AutoEnzyme(; mode = Enzyme.Reverse)")
    @test FreshProcess.part_is_right_with_runtime_activity("Reverse")
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("Mooncake reverse")
    @test FreshProcess.gradient_is_right("AutoMooncake()")
    @test FreshProcess.part_is_right("AutoMooncake()")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers, FreshProcess] begin
    test_working_backend("Mooncake forward")
    @test FreshProcess.gradient_is_right("AutoMooncakeForward()")
    @test FreshProcess.part_is_right("AutoMooncakeForward()")
end

# A sampler records one tape and replays it at new values, which the scenarios
# above do not, as they record a tape for each set of values.
@testitem "A compiled ReverseDiff tape replays at other values" tags =
    [:ad, :reversediff_compiled] begin
    using ADFixtures: problems
    using ForwardDiff, ReverseDiff

    for (; f, x) in problems()
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, x))
        # A posterior needs each `σ` above 0.
        turned = all(>(0), x) ? x ./ 3 : -x
        for values in (turned, 2 .* x .+ 0.1)
            replayed = ReverseDiff.gradient!(similar(values), tape, values)
            @test replayed ≈ ForwardDiff.gradient(f, values)
        end
    end
end

# A sampler also builds one Mooncake rule and calls it at new values.
@testitem "A Mooncake rule works at other values" tags =
    [:ad, :mooncake, :mooncake_reverse] begin
    using ADFixtures: problems
    using ComposableFormulas: _plus
    using ForwardDiff, Mooncake
    using Random: Xoshiro

    for (; f, x) in problems()
        rule = Mooncake.build_rrule(f, x)
        for values in (x, x ./ 3, 2 .* x)
            _, (_, gradient) = Mooncake.value_and_gradient!!(rule, f, values)
            @test gradient ≈ ForwardDiff.gradient(f, values)
        end
    end
    for weight in (nothing, [0.3, -1.0, 2.0, 0.5])
        Mooncake.TestUtils.test_rule(
            Xoshiro(1), _plus, [0.1, 2.0, -0.4, 0.3], [0.0, 1.2, -0.7],
            [1, 3, 2, 3], weight;
            is_primitive = true, mode = Mooncake.ReverseMode
        )
    end
end

# Enzyme cannot prove that a function which holds a matrix leaves it unchanged,
# so it needs to be told, as for the same model written with arrays.
@testitem "Effects held by a function" tags =
    [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] begin
    using ADFixtures: AutoEnzyme, REPRODUCTION
    using DifferentiationInterface: gradient
    using Enzyme: Enzyme
    using ForwardDiff

    function loss(R)
        place(x) = (σ = exp(x[3]), z = x[4:6])
        f(x) = sum(R((intercept = x[1], coef = x[2:2], place = place(x))))
        return f
    end
    x = [0.2, -0.1, -0.5, 0.3, 0.6, -0.2]
    f = loss(REPRODUCTION)
    for mode in (Enzyme.Forward, Enzyme.Reverse)
        backend = AutoEnzyme(; mode, function_annotation = Enzyme.Const)
        @test gradient(f, backend, x) ≈ ForwardDiff.gradient(f, x)
    end
end

# Wren copies the arguments of a model for each gradient. Enzyme can copy an
# object of arrays, and not one that holds single `Float64`s as well. The copy
# needs runtime activity, which Wren sets.
@testitem "Effects can be copied inside a gradient" tags =
    [:ad, :enzyme, :enzyme_reverse] begin
    using ADFixtures: AutoEnzyme, BY_WEEK, MANY, PAIRS, SIZED, TABLE,
        held_effects, turned_effects, walk
    using ComposableFormulas: predictor, offset
    using InferenceAdapters: uncertain
    using DifferentiationInterface: gradient
    using Enzyme: Enzyme
    using ForwardDiff
    using StatsModels: @formula

    f = @formula(log(R) ~ 1 + age + (1 | place))
    group(x) =
        (intercept = x[1], coef = x[2:2], place = (σ = x[3], z = x[4:6]))
    centred(x) =
        (intercept = x[1], coef = x[2:2], place = (σ = x[3], level = x[4:6]))
    all_coefs(x) = (intercept = x[1], coef = x[2:end])
    covariates(x) =
        (intercept = x[1], coef = x[2:4], place = (σ = x[5], z = x[6:8]))
    walks(x) = (
        intercept = x[1], walk_place = (
            σ = (intercept = x[2], place = (σ = x[3], z = x[4:6])),
            z = reshape(x[7:18], 3, 4),
        ),
    )
    cases = (
        (predictor(@formula(log(R) ~ 1), TABLE), x -> (; intercept = x[1]), 1),
        (predictor(f, TABLE), group, 6),
        (predictor(f, TABLE; centred = :place), centred, 6),
        (
            predictor(f, TABLE; centred = (; place = [TABLE[1].place])),
            centred, 6,
        ),
        (uncertain(predictor(f, TABLE); place = (; σ = 0.3)), group, 6),
        (turned_effects(), covariates, 8), (held_effects(), covariates, 8),
        (
            predictor(
                @formula(
                    log(R) ~ 1 + age + (1 | place) + offset(log(1 + week))
                ), TABLE
            ), group, 6,
        ),
        (
            predictor(
                @formula(log(R) ~ 1 + (walk(week) | place)), SIZED;
                separate = (;
                    walk_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))),
                )
            ), walks, 18,
        ),
        (BY_WEEK, all_coefs, 3), (MANY, all_coefs, 40),
    )
    backend = AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
        function_annotation = Enzyme.Const
    )
    for (E, θ, n) in cases
        copied(x) = sum(abs2, deepcopy(E)(θ(x)))
        x = [0.1 + 0.05 * i / n for i in 1:n]
        @test gradient(copied, backend, x) ≈ ForwardDiff.gradient(copied, x)
    end
end

# Everything in the scripts is an untyped global of a fresh process, as when a
# user runs a file.
@testmodule FreshProcess begin
    const SETUP = """
    using ComposableFormulas: predictor
    using StatsModels, ADTypes
    using ForwardDiff, Mooncake, ReverseDiff
    using DifferentiationInterface: gradient
    using Enzyme: Enzyme

    people = [(; age, place) for place in (:n, :s) for age in (:a, :b, :c)]
    formula = @formula(log(R) ~ 1 + age + (1 | place))
    R = predictor(formula, people)
    x = [0.2, 0.1, -0.3, -1.0, 0.5, -0.4]
    function slope(loss)
        step(i) = [j == i ? 1.0e-6 : 0.0 for j in 1:6]
        return [(loss(x + step(i)) - loss(x - step(i))) / 2.0e-6 for i in 1:6]
    end
    right(loss, backend) =
        isapprox(gradient(loss, backend, x), slope(loss); rtol = 1.0e-4)
    # Whether the gradient is right, or an error instead of a wrong one.
    function right_or_refused(loss, backend)
        try
            return right(loss, backend)
        catch e
            e isa Union{ArgumentError, Enzyme.Compiler.EnzymeError} || rethrow()
            return true
        end
    end
    """

    # Losses in which only some parameters are estimated.
    const PARTS = """
    σ, z, intercept, coef = 0.3, [0.5, -0.4], 0.2, [-0.1, 0.3]
    losses = (
        x -> sum(R((intercept = x[1], coef = x[2:3], place = (σ = 0.3, z = z)))),
        x -> sum(R((intercept = x[1], coef = x[2:3], place = (σ = σ, z = x[5:6])))),
        x -> sum(R((; intercept, coef, place = (σ = exp(x[4]), z = x[5:6])))),
        x -> sum(R((; intercept, coef, place = (; σ = exp(x[4]), z)))),
    )
    """

    function gradient_is_right(backend)
        return _succeeds(
            SETUP * """
                parameters(x) = (intercept = x[1], coef = x[2:3], place = (σ = exp(x[4]), z = x[5:6]))
                loss(x) = sum(abs2, R(parameters(x)))
                right(loss, $backend) || exit(1)
                """
        )
    end

    function part_is_right(backend)
        check = occursin("Enzyme", backend) ? "right_or_refused" : "right"
        return _succeeds(
            SETUP * PARTS * """
                using ComposableFormulas, Distributions, InferenceAdapters
                all(loss -> $check(loss, $backend), losses) || exit(1)
                held = InferenceAdapters.uncertain(R; place = (; σ))
                rows = InferenceAdapters.reconstruct_rows
                others(x) = sum(rows(held, x[[1:3; 5:6]]))
                right(others, $backend) || exit(1)
                """
        )
    end

    # With runtime activity Enzyme follows an array that is constant, so only a
    # constant `σ` is refused.
    function part_is_right_with_runtime_activity(mode)
        return _succeeds(
            SETUP * PARTS * """
                mode = Enzyme.set_runtime_activity(Enzyme.$mode)
                backend = AutoEnzyme(; mode)
                all(loss -> right_or_refused(loss, backend), losses) || exit(1)
                all(loss -> right(loss, backend), losses[3:4]) || exit(1)
                """
        )
    end

    function _succeeds(script)
        flags = `--startup-file=no --project=$(Base.active_project())`
        command = `$(Base.julia_cmd()) $flags -e $script`
        return success(pipeline(command; stderr))
    end
end
