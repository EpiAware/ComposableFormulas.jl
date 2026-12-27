@doc raw"""
Marks the names and levels that effects were built from as constant for
Mooncake.jl, so that a gradient does no work for them.
"""
module ComposableFormulasMooncakeExt

using ComposableFormulas: Info, _refuse_own_derivative
using Mooncake: Mooncake, @foldable, @zero_derivative, MinimalCtx, NoTangent

@foldable Mooncake.tangent_type(::Type{Info}) = NoTangent
# A check for Enzyme alone.
@zero_derivative MinimalCtx Tuple{typeof(_refuse_own_derivative), Any}

end
