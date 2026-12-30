# If you know brms or lme4

This page is for people who write formulas in R, and lists what to write here. See [Effects of groups](/tutorials/groups#groups) for what each term means.

## Formulas

| In R                                | Here                                                                                                                            |
|:----------------------------------- |:------------------------------------------------------------------------------------------------------------------------------- |
| `1 + age`, `0 + age`, `age * place` | The same                                                                                                                        |
| `age - 1`                           | `0 + age`                                                                                                                       |
| `age:place`                         | `age & place`                                                                                                                   |
| `age / place`                       | `age + age & place`, as `x / week` divides one column by the other                                                              |
| `(x + week)^2`                      | `x * week`                                                                                                                      |
| `I(x^2)`                            | `x^2`                                                                                                                           |
| `factor(year)`                      | A column of text or symbols in the table                                                                                        |
| `scale(x)`, `x - mean(x)`           | A column in the table, as a function gets one row at a time                                                                     |
| `offset(log(population))`           | The same, after `using ComposableFormulas: offset`                                                                              |
| `ar()`, `arma()`, `gp(week)`        | `trend(week)`, where `trend` is a model from ComposableTimeSeries                                                               |
| `s(age)`                            | `trend(age)`, where `trend = chain(RandomWalk(), Spline(60; every = 16))` is from ComposableTimeSeries and 60 is the oldest age |
| `poly(x, 2)`                        | `x + x^2`, the same curve with other parameters                                                                                 |

[ComposableTimeSeries](https://composabletimeseries.epiaware.org/dev/) has autoregressions, random walks, ARIMA models, Gaussian processes and splines. Its page "Series in a formula using ComposableFormulas" shows how to use one as a term. Its spline is a random walk on the coefficients of B-splines, so it is not the same smooth as the thin plate of mgcv, which `s` uses. Other terms can come from any package, as in [Add a term from your own package](/how-to/new-term#new-term).

## Groups

| In R                            | Here                                                                                |
|:------------------------------- |:----------------------------------------------------------------------------------- |
| `(1 \| place)`                  | The same                                                                            |
| `(0 + x \| place)`              | `(x \| place)`, which has no intercept for each place                               |
| `(1 + x \| place)`              | `(1 \| place) + (x \| place)`, two independent terms with no correlation            |
| `(1 + x \|\| place)`            | `(1 \| place) + (x \| place)`                                                       |
| `(1 \| gr(place, by = region))` | `(1 \| place)`, with `separate = (; place = (; σ = @formula(log(σ) ~ 0 + region)))` |
| `(1 \| place:age)`              | `(1 \| place & age)`                                                                |

## Around the formula
- The left side names the number that the formula gives, not a column of data, and its function is the link.

- Data and weights go in the likelihood, as in [Fitting a formula](/tutorials/fitting#fitting).

- `coefnames` says what each coefficient is.

## Priors

`priors` lists them, and `@uncertain` changes them. Both are from [InferenceAdapters](https://distributionsinference.epiaware.org/dev/).

```julia
using InferenceAdapters: @uncertain, priors

risk = predictor(@formula(logit(p) ~ 1 + age + (1 | place)), people)
priors(risk)
risk = @uncertain risk begin
    intercept ~ Normal(-3, 1)
    coef ~ Normal(0, 2)
    age["Old"] ~ Normal(0, 0.5)
    place.σ ~ Exponential(0.2)
end
```

| In brms                             | Here                                                                      |
|:----------------------------------- |:------------------------------------------------------------------------- |
| `class = "Intercept"`               | `intercept`, which is where every covariate is 0 and not at their average |
| `class = "b"`                       | `coef`                                                                    |
| `class = "b", coef = "ageOld"`      | `age["Old"]`                                                              |
| `class = "b", coef = "ageOld:week"` | `age["Old"] & week`                                                       |
| `class = "sd", group = "place"`     | `place.σ`                                                                 |
| `class = "sd"`                      | One line for each group                                                   |
| `constant(0)`                       | `week = 0`                                                                |

The parameters are a named tuple with the same names, as in `(intercept = 0.0, coef = [0.2, -0.1])`.
