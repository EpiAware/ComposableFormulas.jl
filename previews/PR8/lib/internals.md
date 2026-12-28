# Internal Documentation

Documentation for `ComposableFormulas`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`StatsAPI.coefnames`](#StatsAPI.coefnames-Tuple{ComposableFormulas.Effects})

## Internal API

StatsAPI.coefnames

```julia
coefnames(E::ComposableFormulas.Effects) -> NamedTuple

```

The names of the parameters of `E`, a named tuple with an entry for each part of the formula.

For a group such as `(1 | place)` they are the values of `place`, in the order of `place.z`.

**Arguments**
- `E`: the effects, from [`effects`](/lib/public#ComposableFormulas.effects).

**Examples**

```julia
using ComposableFormulas: effects
using StatsModels

table = [(age = :child, place = :north), (age = :adult, place = :south)]
R = effects(@formula(log(R) ~ 1 + age + (1 | place)), table)
coefnames(R)

# output

(fixed = ["(Intercept)", "age: adult"], place = [:north, :south])
```
