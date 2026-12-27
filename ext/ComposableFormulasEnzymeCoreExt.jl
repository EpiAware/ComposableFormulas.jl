@doc raw"""
Stops Enzyme.jl in forward mode where it has taken a constant parameter for its
own derivative, as the gradient would be wrong.
"""
module ComposableFormulasEnzymeCoreExt

using ComposableFormulas: _refuse_own_derivative
using EnzymeCore: Annotation, BatchDuplicated, Const, Duplicated, EnzymeRules

function EnzymeRules.forward(
        ::EnzymeRules.FwdConfig, ::Const{typeof(_refuse_own_derivative)},
        ::Type{<:Annotation}, x::Annotation
    )
    _own_derivative(x) && throw(
        ArgumentError(
            "Enzyme has taken a parameter that is not being estimated for " *
                "its own derivative, so the gradient would be wrong. This " *
                "happens to a global variable among the parameters. Make it " *
                "`const`, or hold it fixed with `priors` in `effects`"
        )
    )
    return nothing
end

_own_derivative(x) = false
_own_derivative(x::Duplicated{<:AbstractArray}) = x.dval === x.val
_own_derivative(x::BatchDuplicated{<:AbstractArray}) =
    any(d -> d === x.val, x.dval)
# A number has no identity to compare. In several directions at once, a
# parameter that depends on the estimated ones does not have its own value as
# the derivative in all of them. In a single direction it can, as `exp` does.
_own_derivative(x::BatchDuplicated{<:Real, N}) where {N} =
    N > 1 && !iszero(x.val) && all(==(x.val), x.dval)

end
