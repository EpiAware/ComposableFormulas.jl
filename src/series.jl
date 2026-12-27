# The terms over time. The extension on ComposableTimeSeries.jl gives each its
# block, and works out the values.

@doc raw"""
    block(f, n, settings...)

The ComposableTimeSeries.jl block that the term `f(week, settings...)` of a
formula stands for, over `n` steps.

One method is all that a new term needs.
Its parameters, their ranges and so their priors come from the block.
The settings are the numbers written after the columns.

This needs ComposableTimeSeries.jl loaded.

# Arguments
- `f`: the function written in the formula.
- `n`: the number of steps.
- `settings`: the numbers written in the formula.

# Examples

```jldoctest
using ComposableFormulas, StatsModels
using ComposableTimeSeries: SeasonalAR

function season end
ComposableFormulas.block(::typeof(season), n, period) = SeasonalAR(1, period)

days = [(; day) for day in 1:28]
effects(@formula(log(R) ~ 1 + season(day, 7)), days)

# output

effects(@formula(log(R) ~ 1 + season(day, 7)), 28 rows)
```
"""
function block end

_is_series(t) = false
_is_series(t::FunctionTerm) = t.f in (rw, ar, arima, ets, gp) ||
    !isempty(methods(block, Tuple{typeof(t.f), Vararg{Any}}))

# The extension has the method for a term.
_series(t, known) = throw(
    ArgumentError(
        "`$(t.exorig)` needs ComposableTimeSeries. " *
            "Run `using ComposableTimeSeries` first"
    )
)

@doc raw"""
    rw(week)
    rw(week, group)

A random walk in a formula, with a step for each week.

The parameters are `rw_week = (σ, z)`, where `σ` is the size of a step and `z`
has a number for each.
With a group, as in `rw(week, age)`, each value of it has its own walk, and
they share `σ`.
`z` then has a row for each value of the group and a column for each week.

This and the other series share some rules:

- The first column is a number or a date.
  Its smallest gap is one step, and weeks without a row still count.
- A series is centred on its own average over all the steps, so the intercept
  is the average level and not the level in the first week.
- It covers the weeks in `levels`, which is the table unless `effects` is given
  another, so include future weeks there to forecast.

This needs ComposableTimeSeries.jl loaded.

# Arguments
- `week`: the column with the time.
- `group`: a column with a group, for a series in each.

# Examples

```jldoctest
using ComposableFormulas, StatsModels, ComposableTimeSeries

R = effects(@formula(mu ~ 0 + rw(week)), [(; week) for week in 1:3])
R((; rw_week = (σ = 2.0, z = [0.0, 1.0, 1.0])))

# output

3-element Vector{Float64}:
 -2.0
  0.0
  2.0
```
"""
function rw end

@doc raw"""
    ar(week, p = 1)
    ar(week, group, p = 1)

An autoregression of order `p` in a formula, a series that drifts back to its
average.

The parameters are `ar_week = (φ, σ, z)`.
`φ` has `p` partial autocorrelations, each between -1 and 1, so the series is
always stationary.
With `p = 1` it is the share of one week's value that carries into the next.
The rest is as for [`rw`](@ref).

This needs ComposableTimeSeries.jl loaded.

# Arguments
- `week`: the column with the time.
- `group`: a column with a group, for a series in each.
- `p`: the order, a number.

# Examples

```jldoctest
using ComposableFormulas, StatsModels, ComposableTimeSeries

R = effects(@formula(mu ~ 0 + ar(week)), [(; week) for week in 1:3])
R((; ar_week = (φ = [0.5], σ = 1.0, z = [4.0, 0.0, 0.0])))

# output

3-element Vector{Float64}:
  1.6666666666666665
 -0.3333333333333335
 -1.3333333333333335
```
"""
function ar end

@doc raw"""
    arima(week, p, d, q)
    arima(week, group, p, d, q)

An ARIMA model in a formula, with an autoregression of order `p`, `d` sums and
a moving average of order `q`.

The parameters are `arima_week = (θ, σ, φ, z)`, without `θ` or `φ` if its order
is 0.
`φ` has partial autocorrelations, as for [`ar`](@ref).
The rest is as for [`rw`](@ref).

This needs ComposableTimeSeries.jl loaded.

# Arguments
- `week`: the column with the time.
- `group`: a column with a group, for a series in each.
- `p`, `d`, `q`: the orders, as numbers.

# Examples

```jldoctest
using ComposableFormulas, StatsModels, ComposableTimeSeries

weeks = [(; week) for week in 1:10]
effects(@formula(log(R) ~ 1 + arima(week, 1, 1, 0)), weeks)

# output

effects(@formula(log(R) ~ 1 + arima(week, 1, 1, 0)), 10 rows)
```
"""
function arima end

@doc raw"""
    ets(week)
    ets(week, group)

Exponential smoothing with a trend in a formula: a level and a slope that both
change over time.

The parameters are `ets_week = (α, β, σ, z)`, where `α` and `β`, between 0 and
1, are how fast the level and the slope change.
The rest is as for [`rw`](@ref).

This needs ComposableTimeSeries.jl loaded.

# Arguments
- `week`: the column with the time.
- `group`: a column with a group, for a series in each.

# Examples

```jldoctest
using ComposableFormulas, StatsModels, ComposableTimeSeries

effects(@formula(log(R) ~ 1 + ets(week)), [(; week) for week in 1:10])

# output

effects(@formula(log(R) ~ 1 + ets(week)), 10 rows)
```
"""
function ets end

@doc raw"""
    gp(week, m = n)
    gp(week, group, m = n)

A smooth curve in a formula: a Gaussian process with a Matérn 3/2 kernel, from
`m` basis functions.

The parameters are `gp_week = (ℓ, σ, β)`.
`ℓ` is the length scale in steps, `σ` the size of the curve and `β` has a
number for each basis function.
By default there are as many as the `n` steps, which is accurate for a length
scale of about 3 steps or more.
Fewer are faster, and suit longer length scales.
The rest is as for [`rw`](@ref).

This needs ComposableTimeSeries.jl loaded.

# Arguments
- `week`: the column with the time.
- `group`: a column with a group, for a curve in each.
- `m`: the number of basis functions, a number.

# Examples

```jldoctest
using ComposableFormulas, StatsModels, ComposableTimeSeries

effects(@formula(log(R) ~ 1 + gp(week)), [(; week) for week in 1:10])

# output

effects(@formula(log(R) ~ 1 + gp(week)), 10 rows)
```
"""
function gp end
