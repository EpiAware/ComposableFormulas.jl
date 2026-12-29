# [Mooncake extension](@id extension-mooncake)

Marks the names and levels that a predictor was built from as constant for Mooncake.jl, so that a gradient does no work for them.
It also gives a reverse rule for the effects of many groups, as Mooncake would otherwise record every row.
It is loaded with Mooncake.

```@autodocs
Modules = [Base.get_extension(ComposableFormulas, :ComposableFormulasMooncakeExt)]
```
