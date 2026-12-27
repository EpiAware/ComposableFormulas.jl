# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# AD-fixture registry implementing the EpiAwarePackageTools `ADRegistry`
# contract: scenarios (each with a ForwardDiff reference), a backend list,
# and broken/skip bookkeeping, consumed by the shared harness
# (`test/ad/setup.jl`).
module ADFixtures

using ADTypes: AutoForwardDiff, AutoReverseDiff, AutoEnzyme, AutoMooncake,
    AutoMooncakeForward
using DifferentiationInterface: DifferentiationInterface
import DifferentiationInterfaceTest as DIT
import ForwardDiff, ReverseDiff, Enzyme, Mooncake
using ComposableFormulas: ar, arima, effects, ets, gp, logit, rw
using ComposableTimeSeries: ComposableTimeSeries
using Distributions: Binomial, logpdf
using DistributionsInference: logdensity, to_logdensity
using StatsModels: @formula

export scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios, reference_skip_scenarios

# ForwardDiff reference gradient for a scenario function.
function _reference(f, θ, contexts)
    return DifferentiationInterface.gradient(
        f, AutoForwardDiff(), θ, contexts...
    )
end

# Rows for two ages, three places and four weeks.
const TABLE = [
    (; age, place, week = week / 4) for week in 1:4
        for place in (:north, :south, :west) for age in (:child, :adult)
]

# The effects are constants of the module, as Enzyme cannot prove that a
# function which holds a matrix leaves it unchanged. `scenarios.jl` tests
# such a function with the annotation Enzyme asks for.
const REPRODUCTION = effects(@formula(log(R) ~ 1 + age + (1 | place)), TABLE)
const RISK = effects(
    @formula(logit(p) ~ 1 + age * week + (1 | place) + (week | place)), TABLE
)
const LINE = effects(@formula(mu ~ 0 + age & week), TABLE)
# Counts out of 10.
const DEATHS = [mod(3i, 7) for i in eachindex(TABLE)]

# Every parameter of a formula is in `x`, with each `σ` on the log scale.
reproduction(x) = sum(
    abs2,
    REPRODUCTION((fixed = x[1:2], place = (σ = exp(x[3]), z = x[4:6])))
)
function risk(x)
    p = RISK(
        (
            fixed = x[1:4], place = (σ = exp(x[5]), z = x[6:8]),
            week_place = (σ = exp(x[9]), z = x[10:12]),
        )
    )
    return sum(@. DEATHS * log(p) + (10 - DEATHS) * log(1 - p))
end
line(x) = sum(abs2, LINE((; fixed = x)))

# A whole posterior, as a sampler sees it, with every parameter estimated and
# then with some held at a number.
deaths_score(p, deaths) = sum(logpdf.(Binomial.(10, p), deaths))
const POSTERIOR = to_logdensity(RISK, DEATHS; loglik = deaths_score)
posterior(x) = logdensity(POSTERIOR, x)
const PARTLY = to_logdensity(
    effects(
        @formula(logit(p) ~ 1 + age + (1 | place) + (week | place)), TABLE;
        priors = (
            place = (; z = [0.5, -0.2, 0.1]), week_place = (; σ = 0.3),
        )
    ), DEATHS; loglik = deaths_score
)
partly(x) = logdensity(PARTLY, x)

# The posterior of each series, with every parameter estimated.
posterior_of(formula; priors = (;)) = to_logdensity(
    effects(formula, TABLE; priors), DEATHS; loglik = deaths_score
)
const WALKS = posterior_of(@formula(logit(p) ~ 1 + rw(week) + rw(week, age)))
const REGRESSIONS = posterior_of(
    @formula(logit(p) ~ 1 + ar(week, 2) + ar(week, age))
)
const ARIMAS = posterior_of(
    @formula(logit(p) ~ 1 + arima(week, 1, 1, 1) + arima(week, age, 0, 1, 1))
)
const SMOOTHS = posterior_of(@formula(logit(p) ~ 1 + ets(week) + ets(week, age)))
const CURVES = posterior_of(@formula(logit(p) ~ 1 + gp(week) + gp(week, age, 3)))
const HELD = posterior_of(
    @formula(logit(p) ~ 1 + ar(week, age));
    priors = (; ar_week_age = (φ = [0.6], z = [0.1i - 0.2j for i in 1:2, j in 1:4]))
)
walks(x) = logdensity(WALKS, x)
regressions(x) = logdensity(REGRESSIONS, x)
arimas(x) = logdensity(ARIMAS, x)
smooths(x) = logdensity(SMOOTHS, x)
curves(x) = logdensity(CURVES, x)
held(x) = logdensity(HELD, x)

"The scenarios as `(; name, f, x)`."
function problems()
    start(n) = [0.3 * (-1)^i * i / 4 for i in 1:n]
    inside(n) = [0.5 + 0.3 * sin(i) for i in 1:n]
    return [
        (name = "log link, a group", f = reproduction, x = start(6)),
        (name = "logit link, slopes by group", f = risk, x = start(12)),
        (name = "fixed effects alone", f = line, x = start(2)),
        # Each `σ` is on its own scale here, at places 5 and 9, and 3.
        (name = "posterior", f = posterior, x = abs.(start(12))),
        (name = "posterior, some fixed", f = partly, x = abs.(start(6))),
        # Values between 0 and 1 are in the range of every parameter.
        (name = "random walks", f = walks, x = inside(15)),
        (name = "autoregressions", f = regressions, x = inside(18)),
        (name = "ARIMA", f = arimas, x = inside(18)),
        (name = "exponential smoothing", f = smooths, x = inside(19)),
        (name = "smooth curves", f = curves, x = inside(15)),
        (name = "a series, some fixed", f = held, x = inside(2)),
    ]
end

@doc raw"""
    scenarios(; with_reference = false, category = :marginal)

The AD gradient scenarios. Each is a `DIT.Scenario{:gradient, :out}` whose
`res1` carries a ForwardDiff reference when `with_reference = true`.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    out = DIT.Scenario{:gradient, :out}[]
    category === :marginal || return out
    for (; name, f, x) in problems()
        res1 = with_reference ? _reference(f, x, ()) : nothing
        push!(out, DIT.Scenario{:gradient, :out}(f, x; name, res1))
    end
    return out
end

@doc raw"""
    backends()

The AD backends to test, as `(; name, backend)` named tuples.
"""
function backends()
    return [
        (name = "ForwardDiff", backend = AutoForwardDiff()),
        (
            name = "ReverseDiff (tape)",
            backend = AutoReverseDiff(compile = false),
        ),
        (
            name = "ReverseDiff (compiled)",
            backend = AutoReverseDiff(compile = true),
        ),
        (name = "Enzyme forward", backend = AutoEnzyme(mode = Enzyme.Forward)),
        (name = "Enzyme reverse", backend = AutoEnzyme(mode = Enzyme.Reverse)),
        (name = "Mooncake reverse", backend = AutoMooncake(config = nothing)),
        (name = "Mooncake forward", backend = AutoMooncakeForward()),
    ]
end

@doc raw"""
Scenarios broken on every backend, as `name => reason`.

Every entry states its cause, and a scenario that starts passing fails the
suite until it is removed from here.
"""
broken_scenario_names() = Dict{String, String}()

@doc raw"""
Per-backend broken scenarios, as `backend => Dict(scenario => reason)`, for
example `Dict("Enzyme reverse" => Dict("AR" => "needs runtime activity"))`.
"""
backend_broken_scenarios() = Dict{String, Dict{String, String}}()

@doc raw"""
Per-backend scenarios too unstable to run at all, in the same shape, with the
reason each cannot run.
"""
backend_skip_scenarios() = Dict{String, Dict{String, String}}()

# Optional, so it is not defined here: define `benchmark_scenario_names()` in
# this module to return the scenario names the docs benchmark page measures,
# when the full registry makes that build too slow. The managed page reads it
# when it exists.

@doc raw"""
Scenarios whose ForwardDiff reference is not cross-checked against finite
differences (non-smooth ones), as `name => reason`.
"""
reference_skip_scenarios() = Dict{String, String}()

end # module ADFixtures
