# [EnzymeCore extension](@id extension-enzyme-core)

`ComposableFormulasEnzymeCoreExt` is loaded automatically when EnzymeCore is available alongside ComposableFormulas.

## Scope

Stops Enzyme.jl in forward mode where it has taken a constant parameter for its own derivative, as the gradient would be wrong.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableFormulas, :ComposableFormulasEnzymeCoreExt)]
```
