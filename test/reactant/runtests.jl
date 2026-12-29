# The values of a formula under Reactant, and its gradients with Enzyme under
# Reactant, against Julia.
#
# This has its own environment and is not part of `Pkg.test`, as Reactant is
# large, so nothing runs it unless asked:
#
#     julia --project=test/reactant -e 'using Pkg; Pkg.instantiate()'
#     julia --project=test/reactant test/reactant/runtests.jl

using ComposableFormulas: predictor, logit
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using Reactant: Reactant, @jit
using StatsModels: @formula
using Test: @test, @testset

Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))

const TABLE = [
    (;
        age, place, week = week / 4, region = place == :n ? :up : :down,
        pair = Symbol(place, age, week),
    ) for week in 1:4 for place in (:n, :s, :w) for age in (:child, :adult)
]
const PLACE = (σ = 0.3, z = [0.5, -0.2, 0.1])
const SIDES = (:place, :age, :week)

# The formula, its options and its parameters.
const CASES = (
    "an intercept alone" =>
        (@formula(log(R) ~ 1), (;), (; intercept = 0.3)),
    "an intercept alone, as an array" =>
        (@formula(mu ~ 1), (; by = SIDES), (; intercept = 0.3)),
    "coefficients" => (
        @formula(log(R) ~ 1 + age * week), (;),
        (intercept = 0.3, coef = [0.1, -0.2, 0.4]),
    ),
    "no intercept" => (@formula(mu ~ 0 + age), (;), (; coef = [0.1, -0.2])),
    "an array" => (
        @formula(mu ~ 1 + age + week), (; by = SIDES),
        (intercept = 0.3, coef = [0.1, -0.2]),
    ),
    "many groups" => (
        @formula(mu ~ 1 + pair), (;),
        (intercept = 0.3, coef = collect(range(-1, 1; length = 23))),
    ),
    "groups" => (
        @formula(logit(p) ~ 1 + age + (1 | place)), (;),
        (intercept = 0.3, coef = [0.1], place = PLACE),
    ),
    "slopes" => (
        @formula(mu ~ 1 + (week | place)), (;),
        (intercept = 0.3, week_place = PLACE),
    ),
    "a centred group" => (
        @formula(mu ~ 1 + age + (1 | place)), (; centred = :place),
        (
            intercept = 0.3, coef = [0.1],
            place = (σ = 0.3, level = [0.5, 0.2, 0.1]),
        ),
    ),
    "a formula inside a term" => (
        @formula(mu ~ 1 + (1 | place)),
        (; separate = (; place = (; σ = @formula(log(σ) ~ 1 + region)))),
        (
            intercept = 0.3,
            place = (; σ = (intercept = -1.0, coef = [0.2]), PLACE.z),
        ),
    ),
)

@testset "$name" for (name, (formula, options, θ)) in CASES
    E = predictor(formula, TABLE; options...)
    traced = Reactant.to_rarray(θ; track_numbers = true)
    @test Array(@jit(E(traced))) ≈ E(θ)
end

# Each link that has an inverse, as the gradient of one function can be wrong
# where its value is right. A formula with `tanh(x)` on the left runs the
# inverse, `atanh`, and one with `coth(x)` runs `acoth`. Enzyme under Reactant
# 0.2.328 gives both of these the wrong sign without an error, so
# `Project.toml` asks for a later one.
@testset "a gradient through $(formula.lhs)" for (formula, start) in (
        @formula(mu ~ 1 + age + week + (1 | place)) => 0.3,
        @formula(log(R) ~ 1 + age + week + (1 | place)) => 0.3,
        @formula(logit(p) ~ 1 + age + week + (1 | place)) => 0.3,
        @formula(atanh(ρ) ~ 1 + age + week + (1 | place)) => 0.3,
        @formula(tanh(x) ~ 1 + age + week + (1 | place)) => 0.3,
        @formula(coth(x) ~ 1 + age + week + (1 | place)) => 3.0,
        @formula(exp(x) ~ 1 + age + week + (1 | place)) => 3.0,
        @formula(asinh(x) ~ 1 + age + week + (1 | place)) => 0.3,
        @formula(sinh(x) ~ 1 + age + week + (1 | place)) => 0.3,
    )
    E = predictor(formula, TABLE)
    # One number of a traced vector is read as the sum of a part of it.
    parameters(x) = (
        intercept = sum(x[3:3]), coef = x[1:2],
        place = (σ = sum(x[4:4]), z = x[5:7]),
    )
    loss(E, x) = sum(abs2, E(parameters(x)))
    slope(E, x) = Enzyme.gradient(
        Enzyme.Reverse, Enzyme.Const(loss), Enzyme.Const(E), x
    )[2]
    x = [0.1, -0.2, start, 0.4, 0.5, -0.3, 0.2]
    found = Array(@jit(slope(E, Reactant.to_rarray(x))))
    @test all(isfinite, found)
    @test found ≈ ForwardDiff.gradient(x -> loss(E, x), x)
end
