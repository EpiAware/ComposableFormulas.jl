@doc raw"""
Write a formula over a table to make any number in a model depend on age, place
and other groups.

# Examples

```jldoctest
using ComposableFormulas: predictor
using StatsModels

people = [(; age, place) for place in (:n, :s) for age in (:child, :adult)]
R = predictor(@formula(log(R) ~ 1 + age + (1 | place)), people)

# output

predictor(@formula(log(R) ~ 1 + age + (1 | place)), 4 rows)
```
"""
module ComposableFormulas

# Module-scope `using` and `import` statements live here, not in the
# included files.
using Dates: TimeType
using Distributions: Distributions, Distribution, Normal, Uniform,
    UnivariateDistribution, insupport, logpdf, quantile, truncated
using InferenceAdapters: InferenceAdapters, Cell, Level
import InferenceAdapters: estimated_rows, extra_logprior, extra_prior_state,
    named_rows, parameter_rows, path_hint, reconstruct_rows,
    reported_parameters, to_parameter_distribution, value_paths,
    with_named_rows
using InverseFunctions: NoInverse, inverse
using LinearAlgebra: UpperTriangular, logabsdet, norm, qr
using LogExpFunctions: logit
using Statistics: mean, median, std, var
using StatsAPI: offset
using StatsModels: CategoricalTerm, ConstantTerm, ContinuousTerm, DummyCoding,
    FormulaTerm, FunctionTerm, InteractionTerm, InterceptTerm, MatrixTerm,
    StatisticalModel, StatsModels, Term, apply_schema, coefnames, concrete_term,
    modelcols, schema, terms, width, @formula
using Tables: Tables
using PrecompileTools: @compile_workload, @setup_workload
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDSIGNATURES

# Register the standard EpiAware docstring conventions before any
# docstrings are defined (see src/docstrings.jl).
include("docstrings.jl")

# `logit` is the function of LogExpFunctions, for the left side of a formula.
# `predictor` is not exported, as it is a general word.
export logit
# `offset` is the function of StatsAPI, as other packages have it too.
public predictor, offset, Predictor, Parameter, read_term, parameters,
    at_rows, row_effects, labels, model_priors

include("terms.jl")
include("parameters.jl")
include("rotate.jl")
include("parts.jl")
include("hold.jl")
include("arrange.jl")
include("predictor.jl")
include("pooled.jl")
include("formula.jl")
include("priors.jl")
include("fit.jl")
include("names.jl")
include("show.jl")
include("precompile.jl")

end # module ComposableFormulas
