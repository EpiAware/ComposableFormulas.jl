# The gradients of a formula under Reactant, against ForwardDiff.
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
    (; place, week = week / 4) for week in 1:4 for place in (:n, :s, :w)
]
# One number of a traced vector is read as the sum of a part of it.
parameters(x) = (
    intercept = sum(x[1:1]), week_place = (σ = sum(x[2:2]), z = x[3:5]),
)
loss(E, x) = sum(abs2, E(parameters(x)))
slope(E, x) = Enzyme.gradient(
    Enzyme.Reverse, Enzyme.Const(loss), Enzyme.Const(E), x
)[2]

# Each link, as the gradient of one function can be wrong where its value is
# right, with an intercept in its range.
@testset "links" begin
    @testset "a gradient through $(formula.lhs)" for (formula, start) in (
            @formula(mu ~ 1 + (week | place)) => 0.3,
            @formula(log(R) ~ 1 + (week | place)) => 0.3,
            @formula(logit(p) ~ 1 + (week | place)) => 0.3,
            @formula(atanh(ρ) ~ 1 + (week | place)) => 0.3,
            @formula(tanh(x) ~ 1 + (week | place)) => 0.3,
            @formula(coth(x) ~ 1 + (week | place)) => 3.0,
            @formula(exp(x) ~ 1 + (week | place)) => 3.0,
            @formula(asinh(x) ~ 1 + (week | place)) => 0.3,
            @formula(sinh(x) ~ 1 + (week | place)) => 0.3,
        )
        E = predictor(formula, TABLE)
        x = [start, 0.4, 0.5, -0.3, 0.2]
        traced = Reactant.to_rarray(x)
        @test Float64(@jit(loss(E, traced))) ≈ loss(E, x)
        found = Array(@jit(slope(E, traced)))
        @test all(isfinite, found)
        @test found ≈ ForwardDiff.gradient(x -> loss(E, x), x)
    end
end
