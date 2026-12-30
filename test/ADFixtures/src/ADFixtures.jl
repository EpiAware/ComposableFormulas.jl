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
using ComposableFormulas: ComposableFormulas, Parameter, logit, offset,
    predictor
using Distributions: Binomial, Dirichlet, Laplace, Normal, TDist, logpdf,
    product_distribution, truncated
using InferenceAdapters: Level, uncertain, logdensity, to_logdensity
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
const REPRODUCTION = predictor(@formula(log(R) ~ 1 + age + (1 | place)), TABLE)
const RISK = predictor(
    @formula(logit(p) ~ 1 + age * week + (1 | place) + (week | place)), TABLE
)
const LINE = predictor(@formula(mu ~ 0 + age & week), TABLE)
# Counts out of 10.
const DEATHS = [mod(3i, 7) for i in eachindex(TABLE)]

two_groups(x) =
    (intercept = x[1], coef = x[2:2], place = (σ = exp(x[3]), z = x[4:6]))
# Every parameter of a formula is in `x`, with each `σ` on the log scale.
reproduction(x) = sum(
    abs2,
    REPRODUCTION(two_groups(x))
)
function risk(x)
    p = RISK(
        (
            intercept = x[1], coef = x[2:4],
            place = (σ = exp(x[5]), z = x[6:8]),
            week_place = (σ = exp(x[9]), z = x[10:12]),
        )
    )
    return sum(@. DEATHS * log(p) + (10 - DEATHS) * log(1 - p))
end
line(x) = sum(abs2, LINE((; coef = x)))
const COUNTS = predictor(
    @formula(log(mu) ~ 1 + age + (1 | place) + offset(log(1 + week))), TABLE
)
counts(x) = sum(
    abs2, COUNTS(two_groups(x))
)
# Terms with many groups: one for each pair, and a slope for each pair.
const PAIRS = [
    (; row..., pair = Symbol(row.place, row.age, i)) for (i, row) in
        enumerate(TABLE[1:20])
]
all_coefs(x) = (intercept = x[1], coef = x[2:end])
const MANY = predictor(@formula(mu ~ 1 + pair + pair & week), PAIRS)
many(x) = sum(abs2, MANY(all_coefs(x)))
const SLOPES = predictor(@formula(mu ~ 0 + pair & week), PAIRS)
slopes(x) = sum(abs2, SLOPES((; coef = x)))
# A matrix over two columns, from rows in another order.
const BY_WEEK = predictor(
    @formula(mu ~ 1 + age + week), TABLE[mod1.(5 .* eachindex(TABLE), 24)];
    by = (:week, :place, :age)
)
by_week(x) = sum(abs2, cumsum(BY_WEEK(all_coefs(x)); dims = 1))
# A row for each age in each place, in the order of a table of those.
const GROUPS = [
    (; age, place) for age in (:adult, :child)
        for place in (:west, :north, :south)
]
const BY_GROUP = predictor(
    @formula(log(R) ~ 1 + age + (week | age & place)), TABLE;
    by = (GROUPS, :week)
)
by_group(x) = sum(
    abs2, cumsum(
        BY_GROUP(
            (
                intercept = x[1], coef = x[2:2],
                week_age_place = (σ = exp(x[3]), z = x[4:9]),
            )
        ); dims = 2
    )
)

# A whole posterior, as a sampler sees it, with every parameter estimated and
# then with some held at a number.
deaths_score(p, deaths) = sum(logpdf.(Binomial.(10, p), deaths))
const POSTERIOR = to_logdensity(RISK, DEATHS; loglik = deaths_score)
posterior(x) = logdensity(POSTERIOR, x)
const PARTLY = to_logdensity(
    uncertain(
        predictor(
            @formula(logit(p) ~ 1 + age + (1 | place) + (week | place)), TABLE
        ); intercept = -0.4, week_place = (; σ = 0.3)
    ), DEATHS; loglik = deaths_score
)
partly(x) = logdensity(PARTLY, x)
# A group centred on the intercept, whose prior depends on other parameters.
const CENTRED = to_logdensity(
    predictor(
        @formula(logit(p) ~ 1 + age + (1 | place) + (week | place)), TABLE;
        centred = :place
    ), DEATHS; loglik = deaths_score
)
centred(x) = logdensity(CENTRED, x)
# The same with one place centred, and with each `σ` held.
const MIXED_EFFECTS = predictor(
    @formula(logit(p) ~ 1 + age + (1 | place) + (week | place)), TABLE;
    centred = (; place = [TABLE[1].place])
)
const MIXED =
    to_logdensity(MIXED_EFFECTS, DEATHS; loglik = deaths_score)
mixed(x) = logdensity(MIXED, x)
const MIXED_PARTLY = to_logdensity(
    uncertain(
        MIXED_EFFECTS; place = (; σ = 0.4), week_place = (; σ = 0.3)
    ), DEATHS; loglik = deaths_score
)
mixed_partly(x) = logdensity(MIXED_PARTLY, x)
# Covariates that a fit turns into uncorrelated ones, with every number fitted,
# with a centred group, and with some numbers held.
turned_effects(; keywords...) = predictor(
    @formula(logit(p) ~ 1 + age + week + log(1 + week) + (1 | place)), TABLE;
    qr = true, keywords...
)
turned_problem(; keywords...) =
    to_logdensity(turned_effects(; keywords...), DEATHS; loglik = deaths_score)
const TURNED = turned_problem()
turned(x) = logdensity(TURNED, x)
const TURNED_CENTRED = turned_problem(; centred = :place)
turned_centred(x) = logdensity(TURNED_CENTRED, x)
const TURNED_PARTLY = to_logdensity(
    uncertain(
        turned_effects(; centred = (; place = [TABLE[1].place]));
        place = (; σ = 0.4)
    ), DEATHS; loglik = deaths_score
)
turned_partly(x) = logdensity(TURNED_PARTLY, x)
# A regression with no priors.
const NO_PRIORS = to_logdensity(
    predictor(
        @formula(logit(p) ~ 1 + age + week + log(1 + week)), TABLE; qr = true
    ), DEATHS; loglik = deaths_score, priors = false
)
no_priors(x) = logdensity(NO_PRIORS, x)
# One prior for several numbers.
const T_PRIOR = 2.5 * TDist(3)
with_t_prior(formula; keywords...) = to_logdensity(
    uncertain(
        predictor(formula, TABLE; keywords...),
        :intercept => T_PRIOR, :coef => T_PRIOR
    ), DEATHS; loglik = deaths_score
)
const ONE_PRIOR = with_t_prior(@formula(logit(p) ~ 1 + age + week))
one_prior(x) = logdensity(ONE_PRIOR, x)
const ONE_PRIOR_TURNED =
    with_t_prior(@formula(logit(p) ~ 1 + week + log(1 + week)); qr = true)
one_prior_turned(x) = logdensity(ONE_PRIOR_TURNED, x)
# A prior of another type for the intercept, by itself, and for the slopes, with
# one held and one that cannot go below 0.
own_priors(given...; keywords...) = to_logdensity(
    uncertain(
        predictor(
            @formula(logit(p) ~ 1 + age + week + log(1 + week)), TABLE;
            keywords...
        ), :intercept => T_PRIOR, given...
    ), DEATHS; loglik = deaths_score
)
const OWN_INTERCEPT = own_priors(:coef => Normal(0, 2))
own_intercept(x) = logdensity(OWN_INTERCEPT, x)
const OWN_SLOPES = own_priors(:week => T_PRIOR, "log(1 + week)" => Laplace())
own_slopes(x) = logdensity(OWN_SLOPES, x)
const OWN_LIMITED = own_priors(
    Level(:age, :adult) => 0.5, :week => truncated(Normal(); lower = 0)
)
own_limited(x) = logdensity(OWN_LIMITED, x)
const OWN_TURNED = own_priors(:week => T_PRIOR; qr = true)
own_turned(x) = logdensity(OWN_TURNED, x)
# More than 8 coefficients, groups and rows, with a name beside each. A vector
# of a name and a number that grows inside a gradient is right in Enzyme when
# it is short, and wrong without an error when it is long.
const WIDE_TABLE = [
    (; age = Symbol(:age, age), place, week = week / 4)
        for week in 1:2 for place in 1:9 for age in 1:10
]
const WIDE = to_logdensity(
    uncertain(
        predictor(
            @formula(logit(p) ~ 1 + age + week + (1 | place)), WIDE_TABLE
        ),
        Level(:age, :age2) => 0.5, Level(:age, :age3) => T_PRIOR,
        Level(:age, :age4) => Laplace(), Level(:age, :age5) => Normal(0, 2)
    ), [mod(i, 7) for i in eachindex(WIDE_TABLE)]; loglik = deaths_score
)
wide(x) = logdensity(WIDE, x)

# One coefficient held at a number, without and with `qr`.
held_effects(; keywords...) =
    uncertain(
    turned_effects(; qr = false, keywords...), Level(:age, :adult) => 0.5
)
held_problem(; keywords...) =
    to_logdensity(held_effects(; keywords...), DEATHS; loglik = deaths_score)
const HELD = held_problem()
one_held(x) = logdensity(HELD, x)
const HELD_TURNED = held_problem(; qr = true, centred = :place)
one_held_turned(x) = logdensity(HELD_TURNED, x)

# A term as another package adds one: a walk in each place, with `σ` and `z`.
struct Walk end
# One with a prior for a whole array: shares that add up to 1 in each column.
# Enzyme refuses the density of a `Dirichlet` that holds a `Vector`.
struct Weights{N} <: AbstractVector{Float64}
    values::NTuple{N, Float64}
end
Base.size(::Weights{N}) where {N} = (N,)
Base.@propagate_inbounds Base.getindex(w::Weights, i::Int) = w.values[i]
struct Shares end
struct SharesTerm end
const SHARES_PRIOR = product_distribution(
    Dirichlet(Weights((1.0, 2.0, 3.0))), Dirichlet(Weights((4.0, 1.0, 1.0)))
)
ComposableFormulas.read_term(::Shares, columns, data, known) = SharesTerm()
ComposableFormulas.parameters(::SharesTerm) =
    (; share = Parameter(3, 2; lower = 0, upper = 1, prior = SHARES_PRIOR))
ComposableFormulas.model_priors(::SharesTerm) = ()
ComposableFormulas.at_rows(::SharesTerm, data) =
    mod1.(eachindex(data.week), 6)
ComposableFormulas.row_effects(at::Vector{Int}, θ) = θ.share[at]
const shares = Shares()
const SHARES = to_logdensity(
    predictor(@formula(logit(p) ~ 1 + age + shares(week)), TABLE), DEATHS;
    loglik = deaths_score
)
# From any numbers above 0, as a density has none beside the shares.
function shared_out(x)
    each = reshape(x[3:8], 3, 2)
    return logdensity(SHARES, [x[1:2]; vec(each ./ sum(each; dims = 1))])
end
struct WalkTerm
    levels::Vector
end
ComposableFormulas.read_term(::Walk, columns, data, known, group) =
    WalkTerm(unique(known[group]))
ComposableFormulas.parameters(w::WalkTerm) =
    (σ = Parameter(; lower = 0), z = Parameter(length(w.levels), 4))
ComposableFormulas.at_rows(w::WalkTerm, data) =
    CartesianIndex.(Int.(indexin(data.place, w.levels)), Int.(4 .* data.week))
ComposableFormulas.row_effects(at::Vector{<:CartesianIndex}, θ) =
    cumsum(θ.σ .* θ.z; dims = 2)[at]
const trend = Walk()
const WALKS = to_logdensity(
    predictor(@formula(logit(p) ~ 1 + age + (trend(week) | place)), TABLE),
    DEATHS; loglik = deaths_score
)
walks(x) = logdensity(WALKS, x)

# A walk in each place with a `σ` of its own, given by a formula that has a term
# of another package as well.
struct OwnWalk end
struct OwnWalkTerm
    levels::Vector
end
ComposableFormulas.read_term(
    ::OwnWalk, columns, data, known, group; separate = ()
) = OwnWalkTerm(unique(known[group]))
ComposableFormulas.parameters(w::OwnWalkTerm) = (
    σ = Parameter(length(w.levels); lower = 0),
    z = Parameter(length(w.levels), 4),
)
ComposableFormulas.at_rows(w::OwnWalkTerm, data) =
    CartesianIndex.(Int.(indexin(data.place, w.levels)), Int.(4 .* data.week))
struct Bend end
struct BendTerm end
ComposableFormulas.read_term(::Bend, columns, data, known) = BendTerm()
ComposableFormulas.parameters(::BendTerm) = (; height = Parameter())
ComposableFormulas.at_rows(::BendTerm, data) = Float64.(data.size)
ComposableFormulas.row_effects(x::Vector{Float64}, θ) = θ.height .* x .^ 2
const walk = OwnWalk()
const bend = Bend()
const SIZED = [
    (; row..., size = row.place == TABLE[1].place ? 0.5 : 1.5) for row in TABLE
]
const POOLED = to_logdensity(
    predictor(
        @formula(logit(p) ~ 1 + age + (walk(week) | place)), SIZED;
        separate = (;
            walk_place = (;
                σ = @formula(log(σ) ~ 1 + bend(size) + (1 | place)),
            ),
        )
    ), DEATHS; loglik = deaths_score
)
pooled(x) = logdensity(POOLED, x)

# An intercept alone is one number: by itself, in the levels of a group, beside
# a walk, and in the formula of the walk's `σ`.
alone_problem(formula; keywords...) = to_logdensity(
    predictor(formula, SIZED; keywords...), DEATHS; loglik = deaths_score
)
const ALONE = alone_problem(@formula(logit(p) ~ 1))
alone(x) = logdensity(ALONE, x)
const WALK_ALONE = @formula(logit(p) ~ 1 + (walk(week) | place))
const ALONE_OWN = alone_problem(WALK_ALONE; separate = (; walk_place = :σ))
alone_own(x) = logdensity(ALONE_OWN, x)
const ALONE_ONE_SIZE = alone_problem(
    WALK_ALONE; separate = (; walk_place = (; σ = @formula(log(σ) ~ 1)))
)
alone_one_size(x) = logdensity(ALONE_ONE_SIZE, x)
const ALONE_POOLED = alone_problem(
    WALK_ALONE;
    separate = (; walk_place = (; σ = @formula(log(σ) ~ 1 + (1 | place))))
)
alone_pooled(x) = logdensity(ALONE_POOLED, x)
const ALONE_CENTRED = alone_problem(
    @formula(logit(p) ~ 1 + (1 | place) + (walk(week) | place));
    centred = :place
)
alone_centred(x) = logdensity(ALONE_CENTRED, x)

"The scenarios as `(; name, f, x)`."
function problems()
    start(n) = [0.3 * (-1)^i * i / 4 for i in 1:n]
    return [
        (name = "log link, a group", f = reproduction, x = start(6)),
        (name = "logit link, slopes by group", f = risk, x = start(12)),
        (name = "many groups", f = many, x = start(40)),
        (name = "many groups alone", f = slopes, x = start(20)),
        (name = "coefficients alone", f = line, x = start(2)),
        (name = "an offset", f = counts, x = start(6)),
        (name = "an array by week", f = by_week, x = start(3)),
        (name = "a matrix by group", f = by_group, x = start(9)),
        # Each `σ` is on its own scale here, at places 5 and 9, and 3.
        (name = "posterior", f = posterior, x = abs.(start(12))),
        (name = "a term of another package", f = walks, x = abs.(start(15))),
        (name = "posterior, a centred group", f = centred, x = abs.(start(10))),
        (name = "posterior, centred in part", f = mixed, x = abs.(start(10))),
        (
            name = "posterior, centred in part, some fixed", f = mixed_partly,
            x = start(8),
        ),
        (name = "posterior, one held", f = one_held, x = abs.(start(7))),
        (
            name = "posterior, one held and qr", f = one_held_turned,
            x = abs.(start(7)),
        ),
        (name = "likelihood alone", f = no_priors, x = abs.(start(4)) / 3),
        (name = "posterior, one scaled t prior", f = one_prior, x = start(3)),
        (
            name = "posterior, one scaled t prior and qr", f = one_prior_turned,
            x = start(3),
        ),
        (
            name = "posterior, a t prior for the intercept", f = own_intercept,
            x = start(4),
        ),
        (
            name = "posterior, slopes with priors of three types",
            f = own_slopes, x = start(4),
        ),
        (
            name = "posterior, a held slope and one with a limit",
            f = own_limited, x = abs.(start(3)),
        ),
        (
            name = "posterior, priors of two types and qr", f = own_turned,
            x = start(4),
        ),
        (
            name = "posterior, many coefficients and groups", f = wide,
            x = abs.(start(20)) / 3,
        ),
        (
            name = "posterior, one prior for a whole array", f = shared_out,
            x = [-0.4, 0.3, 0.4, 0.3, 0.7, 0.9, 0.5, 0.2],
        ),
        (name = "posterior, qr", f = turned, x = abs.(start(8))),
        (
            name = "posterior, qr and a centred group", f = turned_centred,
            x = abs.(start(8)),
        ),
        (
            name = "posterior, qr and some fixed", f = turned_partly,
            x = start(7),
        ),
        # Small, so that no risk rounds to 1 when a test doubles the values.
        (name = "posterior, pooled", f = pooled, x = abs.(start(20) / 3)),
        (name = "intercept alone", f = alone, x = start(1)),
        (
            name = "intercept alone, a walk with its own σ", f = alone_own,
            x = abs.(start(16) / 3),
        ),
        (
            name = "intercept alone, a walk with one σ from a formula",
            f = alone_one_size, x = abs.(start(14) / 3),
        ),
        (
            name = "intercept alone, a pooled walk", f = alone_pooled,
            x = abs.(start(18) / 3),
        ),
        (
            name = "intercept alone, in the levels beside a walk",
            f = alone_centred, x = abs.(start(20) / 3),
        ),
        (name = "posterior, some fixed", f = partly, x = abs.(start(8))),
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
