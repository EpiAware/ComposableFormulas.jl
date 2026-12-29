# Fitting a formula

This page is for anyone with data that depend on age, place or other groups, who wants to estimate the effects. It assumes you have read [Effects of groups](/tutorials/groups#groups). The example estimates the risk of death by age and place, from counts of cases and deaths. The code on this page uses these packages:

```julia
using Pkg
Pkg.add([
    PackageSpec(url = "https://github.com/EpiAware/ComposableFormulas.jl"),
    PackageSpec(url = "https://github.com/EpiAware/DistributionsInference.jl", rev = "18ba246b3da2202d4c08a44c20949eb6c58a4413"),
])
Pkg.add([
    "StatsModels", "Distributions", "DataFramesMeta", "AlgebraOfGraphics",
    "CairoMakie", "StableRNGs", "Wren", "ForwardDiff"
])
```

## The data

We choose the effects, and draw the deaths among 300 cases of each age in each place.

```julia
using ComposableFormulas: predictor, logit
using StatsModels, Distributions
using DataFramesMeta, AlgebraOfGraphics, CairoMakie
using StableRNGs: StableRNG

ages = ["Child", "Adult", "Old"]
places = ["North", "South", "East", "West", "Coast", "Hills", "City", "Lakes"]
people = DataFrame([(; age, place) for place in places for age in ages])

risk = predictor(@formula(logit(p) ~ 1 + age + (1 | place)), people)
truth = (
    intercept = -3.0, coef = [1.0, 2.5],
    place = (σ = 0.5, z = [-1.2, 0.3, 1.1, -0.2, 0.8, -0.9, 0.1, 0.4]),
)
deaths = rand.(StableRNG(1), Binomial.(300, risk(truth)));
```

`deaths` has 24 counts, one for each age in each place.

## The priors

Every parameter has a prior, which `priors` shows.

```julia
using ComposableFormulas: priors

priors(risk).intercept
```

```
Normal distribution
Parameters:
  μ = 0.0
  σ = 1.0
```

These are on the scale of the link. On the logit scale `Normal(0, 1)` puts the risk for a child near a half, and we expect it to be far smaller. `priors` in `predictor` replaces a prior by its name, and leaves the others as they are. `coef` is the prior of every coefficient other than the intercept.

```julia
risk = predictor(
    @formula(logit(p) ~ 1 + age + (1 | place)), people;
    priors = (; intercept = Normal(-3, 1), coef = Normal(0, 2))
)
priors(risk).place.σ
```

```
Truncated Normal distribution
Parameters:
  μ = 0.0
  σ = 0.5
Truncation:
  lower = 0.0
```

`σ` still has the default, half of a normal distribution, as we did not replace it. A number in place of a distribution holds a parameter fixed, as in `place = (; σ = 0.5)`.

## The fit

[InferenceAdapters](https://distributionsinference.epiaware.org/dev/) turns the formula, the data and a likelihood into a model. The likelihood gets the risk for each row as a vector. You write it, so weights for the rows go there, as in `sum(weights .* logpdf.(...))`. A sampler can try values so far out that a risk rounds to 1, which `Binomial` refuses. With `check_args = false` it scores them, and the sampler turns back.

```julia
using InferenceAdapters: from_inference, to_parameters, to_wren
using Wren, ForwardDiff

died(p) = Binomial(300, p; check_args = false)
loglik(p, deaths) = sum(logpdf.(died.(p), deaths))
model = to_wren(risk, deaths; loglik)
chain = Wren.nuts(
    StableRNG(2), model, 1000, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
);
```

`chain` has 1,000 draws of every parameter. `to_turing` gives the same model for Turing, and `to_logdensity` a log density for any other sampler. For a formula without groups or series, `to_logdensity` with `priors = false` is the likelihood alone, for a maximum likelihood fit.

With many records in each place, `centred = :place` in `predictor` makes the fit much faster. With 20 places and 50 records in each it was about 50 times as fast in our test. The model is the same, but the chain has `place.level`, the intercept of each place, instead of `place.z`. Without it, a dense mass matrix gave about 6 times as many effective samples for each second there:

```julia
warmup_stages = Wren.DynamicHMC.default_warmup_stages(; M = Symmetric)
```

With few records in each place, use neither.

If a few places have many records and most have almost none, centre only the few. `centred = (; place = >=(50))` centres each place with 50 or more rows in the table, and `centred = (; place = ["north"])` those that are named. With 3 places of 100 records and 17 of a single one, it was at least 3 times as fast as either of the others. If most places have more than that, `centred = :place` was the fastest.

A number in place of a prior holds a parameter fixed, and pairs name single coefficients. `priors = (; coef = ["age: Adult" => 0, "age: Old" => Normal(0, 0.5)])` holds the first at 0, gives the second its own prior, and leaves the others with the default.

With covariates that are correlated or far from 0, such as two temperatures, `qr = true` makes the fit faster. The model and the priors are the same, and `to_parameters` gives the usual coefficients.

## The effects

`to_parameters` gives the draws of each parameter. The bars are 90% intervals, and the crosses the effects that drew the data, both compared with a child.

```julia
draws = reduce(hcat, to_parameters(risk, chain).coef)
estimates = DataFrame(
    name = coefnames(risk).coef, truth = truth.coef,
    lower = quantile.(eachrow(draws), 0.05),
    upper = quantile.(eachrow(draws), 0.95)
)
by_name = :name => sorter(estimates.name...) => ""
draw(
    data(estimates) * (
        mapping(by_name, :lower, :upper) *
            visual(Rangebars; linewidth = 6, alpha = 0.4) +
            mapping(by_name, :truth) * visual(Scatter; marker = :xcross)
    );
    axis = (; ylabel = "Effect (logit scale)")
)
```

The fit recovers both.

## The risk in each group

`from_inference` gives the risk in each row, for every draw. The bars are 90% intervals, the crosses the true risks, and the circles the share who died.

```julia
fits = reduce(hcat, from_inference(risk, chain; each = true))
summary = @transform(
    people, :lower = 100 .* quantile.(eachrow(fits), 0.05),
    :upper = 100 .* quantile.(eachrow(fits), 0.95),
    :truth = 100 .* risk(truth), :share = 100 .* deaths ./ 300
)
by_place = :place => sorter(places...) => "Place"
draw(
    data(summary) * (
        mapping(by_place, :lower, :upper) *
            visual(Rangebars; linewidth = 6, alpha = 0.4) +
            mapping(by_place, :truth) * visual(Scatter; marker = :xcross) +
            mapping(by_place, :share) *
            visual(Scatter; marker = :circle, color = :transparent, strokewidth = 1)
    ) * mapping(; row = :age => sorter(ages...));
    axis = (; ylabel = "Risk of death (%)"),
    facet = (; linkyaxes = :none), figure = (; size = (800, 600))
)
```

Each place borrows from the others, so the fit is closer to the true risks than the shares are.

To get the risk for other rows, use the same chain with `from_inference(predictor(risk, table), chain; each = true)`.

## A fit as the prior of the next

When more data come in, the result can be the prior of the next fit. With Bijectors loaded, `law = to_parameter_distribution(risk, chain)` is one distribution over all the parameters. `to_wren(with_priors(risk, law), more_deaths; loglik)` then starts from it. Both functions are from InferenceAdapters.
- The distribution is a normal approximation. With groups, use `centred = :place` in both fits. In our tests the interval of `σ` was then up to 12% shorter than from both sets of data in one fit, and up to 40% without it. Fit all the data at once where you can.

- It does not work after a fit with `qr`, whose numbers depend on the covariates of the first table.
