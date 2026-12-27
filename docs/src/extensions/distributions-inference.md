# [Distributions + DistributionsInference extension](@id extension-distributions-inference)

`ComposableFormulasDistributionsInferenceExt` is loaded automatically when Distributions + DistributionsInference is available alongside ComposableFormulas.

## Scope

Lets DistributionsInference.jl fit a formula: `to_logdensity`, `to_wren` and `to_turing` take effects in place of a distribution, and the likelihood receives the number for each row.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableFormulas, :ComposableFormulasDistributionsInferenceExt)]
```
