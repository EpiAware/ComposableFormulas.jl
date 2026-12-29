# Formulas in a patient pathway

This page is for anyone who follows patients through several events, with delays and risks that depend on who they are. It assumes you have read [Effects of groups](/tutorials/groups#groups). The code on this page uses these packages:

```julia
using Pkg
Pkg.add([
    PackageSpec(url = "https://github.com/EpiAware/ComposableFormulas.jl"),
    PackageSpec(url = "https://github.com/EpiAware/DistributionsInference.jl", rev = "18ba246b3da2202d4c08a44c20949eb6c58a4413"),
    PackageSpec(url = "https://github.com/EpiAware/ComposedDistributions.jl", rev = "b7e1e9c8cfa4c7c169b2227028089cbf1849c1b1"),
    PackageSpec(url = "https://github.com/EpiAware/ConvolvedDistributions.jl", rev = "50dd8aceaec2e9a1fd80be0920699bbb970940a7"),
])
Pkg.add([
    "StatsModels", "Distributions", "DataFramesMeta", "AlgebraOfGraphics",
    "CairoMakie", "StableRNGs", "Wren", "ForwardDiff"
])
```

## A formula for each number

The delay from onset to admission depends on age and place, and the risk of death on age. Each has a formula of its own, for the same table with a row for each patient.

```julia
using ComposableFormulas: predictor, logit
using StatsModels, Distributions, ComposedDistributions
using DataFramesMeta, AlgebraOfGraphics, CairoMakie
using StableRNGs: StableRNG

patients = DataFrame(
    [
        (; age, place) for _ in 1:50 for place in ["North", "South"]
            for age in ["Child", "Adult", "Old"]
    ]
)
delay = predictor(@formula(mu ~ 1 + age + place), patients)
risk = predictor(@formula(logit(p) ~ 1 + age), patients);
```

## A pathway for each patient

[ComposedDistributions](https://composeddistributions.epiaware.org/dev/) joins delays and outcomes into one distribution. Its parameters are ordinary numbers, so the values of a formula go straight in.

```julia
pathway(mu, p) = sequential(
    :onset_admit => LogNormal(mu, 0.5),
    :outcome => resolve(
        :death => (Gamma(2.0, 4.0), p), :discharge => Gamma(3.0, 3.0)
    )
)
θ_delay = (intercept = 0.7, coef = [0.3, 0.7, 0.6])
θ_risk = (intercept = -3.0, coef = [1.0, 2.5])
pathways = pathway.(delay(θ_delay), risk(θ_risk));
```

A draw from each pathway is the record of one patient.

```julia
records = rand.(Ref(StableRNG(1)), pathways)
first(records)
```

```
(onset_admit = 1.5430175736154836, outcome = (death = missing, discharge = 12.284251407161696))
```

This patient was discharged, so there is no time to death.

```julia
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
```

Older people are admitted later and die more often, and delays are longer in the South.

## Both formulas in one fit

The records depend on the parameters of both formulas, so one Wren model estimates them all. Each formula becomes a part of it, built once with `to_wren`. In the model `delay ~ delays` draws the parameters of the delay from their priors, and gives the number for each patient.

```julia
using InferenceAdapters: from_inference, to_parameters, to_wren
using Wren, ForwardDiff

risk = predictor(
    @formula(logit(p) ~ 1 + age), patients;
    priors = (; intercept = Normal(-3, 1), coef = Normal(0, 2))
)

@wren function hospital(delays, risks, records)
    mu = delay ~ delays
    p = risk ~ risks
    @addloglikelihood sum(logpdf.(pathway.(mu, p), records))
end

chain = Wren.nuts(
    StableRNG(2), hospital(to_wren(delay), to_wren(risk), records), 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
);
```

`prefix` says which of the two to read back. Here are the effects from both, as 90% intervals, with crosses at the values that drew the records.

```julia
function compared(E, θ, prefix)
    coef = reduce(hcat, to_parameters(E, chain; prefix).coef)
    return DataFrame(
        name = coefnames(E).coef, truth = θ.coef,
        lower = quantile.(eachrow(coef), 0.05),
        upper = quantile.(eachrow(coef), 0.95), on = "$prefix"
    )
end
estimates = vcat(
    compared(delay, θ_delay, :delay), compared(risk, θ_risk, :risk)
)
draw(
    data(estimates) * mapping(; col = :on) * (
        mapping(:name => "", :lower, :upper) *
            visual(Rangebars; linewidth = 6, alpha = 0.4) +
            mapping(:name => "", :truth) * visual(Scatter; marker = :xcross)
    );
    axis = (; ylabel = "Effect", xticklabelrotation = 0.4),
    facet = (; linkxaxes = :none, linkyaxes = :none),
    figure = (; size = (800, 350))
)
```

The fit recovers the effects on the delay and on the risk. `from_inference(delay, chain; prefix = :delay, each = true)` gives the log of the median delay for each patient, for every draw. `to_turing` gives the same parts for a Turing model.
