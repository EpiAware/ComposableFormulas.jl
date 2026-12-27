# # [Formulas in a patient pathway](@id pathway)
#
# This page is for anyone who follows patients through several events, with delays and risks that depend on who they are.
# It assumes you have read [Effects of groups](@ref groups).
#
# ## A formula for each number
#
# The delay from onset to admission depends on age and place, and the risk of death on age.
# Each has a formula of its own, for the same table with a row for each patient.

using ComposableFormulas: effects, logit
using StatsModels, Distributions, ComposedDistributions
using DataFramesMeta, AlgebraOfGraphics, CairoMakie
using StableRNGs: StableRNG

patients = DataFrame(
    [
        (; age, place) for _ in 1:100 for place in ["North", "South"]
            for age in ["Child", "Adult", "Old"]
    ]
)
delay = effects(@formula(mu ~ 1 + age + (1 | place)), patients)
risk = effects(@formula(logit(p) ~ 1 + age), patients);

# ## A pathway for each patient
#
# [ComposedDistributions](https://composeddistributions.epiaware.org/dev/) joins delays and outcomes into one distribution.
# Its parameters are ordinary numbers, so the values of a formula go straight in.

pathway(mu, p) = sequential(
    :onset_admit => LogNormal(mu, 0.5),
    :outcome => resolve(
        :death => (Gamma(2.0, 4.0), p), :discharge => Gamma(3.0, 3.0)
    )
)
θ_delay = (fixed = [1.0, 0.3, 0.7], place = (σ = 0.3, z = [-1.0, 1.0]))
θ_risk = (; fixed = [-3.0, 1.0, 2.5])
pathways = pathway.(delay(θ_delay), risk(θ_risk));

# A draw from each pathway is the record of one patient.

records = rand.(Ref(StableRNG(1)), pathways)
first(records)

# This patient was discharged, so there is no time to death.

seen = @transform(
    patients, :days = [r.onset_admit for r in records],
    :outcome = [ismissing(r.outcome.death) ? "Discharged" : "Died" for r in records]
)
by_age = :age => sorter("Child", "Adult", "Old") => "Age"
draw(
    data(seen) *
        mapping(
        by_age, :days => "Days from onset to admission";
        color = :outcome => "Outcome", dodge_x = :outcome, col = :place
    ) * visual(Scatter; alpha = 0.6),
    scales(DodgeX = (; width = 0.5)); figure = (; size = (800, 350))
)

# Older people are admitted later and die more often, and delays are longer in the South.
#
# ## The parameters of both formulas together
#
# The log density of the records depends on the parameters of both formulas, so one fit can estimate them all.
# Here all but one stay at the values that drew the records.

loglik(θ_delay, θ_risk) =
    sum(logpdf.(pathway.(delay(θ_delay), risk(θ_risk)), records))
old = 1.0:0.1:4.0
curve = DataFrame(;
    old, loglik = [loglik(θ_delay, (; fixed = [-3.0, 1.0, b])) for b in old]
)
draw(
    data(curve) *
        mapping(
        :old => "Effect of old age on the risk (logit scale)",
        :loglik => "Log density"
    ) * visual(Lines; linewidth = 2) +
        mapping([2.5]) * visual(VLines; linestyle = :dash)
)

# The curve is highest near the dashed line, the effect that drew the records.
