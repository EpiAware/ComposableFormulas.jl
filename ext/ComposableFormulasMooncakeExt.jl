@doc raw"""
Marks the names and levels that a predictor was built from as constant for
Mooncake.jl, so that a gradient does no work for them, and gives a reverse rule
for the effects of many groups.
"""
module ComposableFormulasMooncakeExt

using ComposableFormulas: Info, _plus, _refuse_own_derivative
using Mooncake: Mooncake, @foldable, @is_primitive, @zero_derivative, CoDual,
    MinimalCtx, NoRData, NoTangent, ReverseMode, primal, tangent

@foldable Mooncake.tangent_type(::Type{Info}) = NoTangent
# A check for Enzyme alone.
@zero_derivative MinimalCtx Tuple{typeof(_refuse_own_derivative), Any}

# Mooncake records every element of the loop in `_plus`, and its reverse is one
# loop. Forward mode follows the loop itself.
const _Weight = Union{Nothing, Vector{Float64}}
@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(_plus), Vector{Float64}, Vector{Float64}, Vector{Int}, _Weight,
}
function Mooncake.rrule!!(
        ::CoDual{typeof(_plus)}, x::CoDual{Vector{Float64}},
        padded::CoDual{Vector{Float64}}, at::CoDual{Vector{Int}},
        weight::CoDual{<:_Weight}
    )
    β, i, w = primal(padded), primal(at), primal(weight)
    y = _plus(primal(x), β, i, w)
    ȳ = zero(y)
    function _plus_back!!(::NoRData)
        tangent(x) .+= ȳ
        _back!(tangent(padded), tangent(weight), ȳ, β, i, w)
        return ntuple(_ -> NoRData(), Val(5))
    end
    return CoDual(y, ȳ), _plus_back!!
end
function _back!(β̄, _, ȳ, β, at, ::Nothing)
    for i in eachindex(ȳ, at)
        β̄[at[i]] += ȳ[i]
    end
    return nothing
end
function _back!(β̄, w̄, ȳ, β, at, w)
    for i in eachindex(ȳ, at, w)
        β̄[at[i]] += ȳ[i] * w[i]
        w̄[i] += ȳ[i] * β[at[i]]
    end
    return nothing
end

end
