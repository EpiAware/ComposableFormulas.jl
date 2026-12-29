# Internal Documentation

Documentation for `ComposableFormulas`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`StatsAPI.coefnames`](#StatsAPI.coefnames-Tuple{ComposableFormulas.Predictor})

## Internal API

StatsAPI.coefnames

```julia
coefnames(E::ComposableFormulas.Predictor) -> Any

```

The names of the coefficients and groups of `E`, a named tuple.

`coef` has a name for each coefficient, other than the intercept.

For a group such as `(1 | place)` they are the values of `place`, in the order of `place.z`.

**Arguments**
- `E`: the predictor, from [`predictor`](/lib/public#ComposableFormulas.predictor).

**Examples**

```julia
using ComposableFormulas: predictor
using StatsModels

table = [(age = :child, place = :north), (age = :adult, place = :south)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), table)
coefnames(R)

# output

(coef = ["age: adult"], place = [:north, :south])
```
