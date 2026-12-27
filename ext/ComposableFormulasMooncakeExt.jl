@doc raw"""
Marks the names and levels that effects were built from as constant for
Mooncake.jl, so that a gradient does no work for them.
"""
module ComposableFormulasMooncakeExt

using ComposableFormulas: Info
using Mooncake: Mooncake, @foldable, NoTangent

@foldable Mooncake.tangent_type(::Type{Info}) = NoTangent

end
