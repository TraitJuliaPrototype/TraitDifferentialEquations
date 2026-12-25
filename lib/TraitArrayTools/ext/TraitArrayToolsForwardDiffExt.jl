# ForwardDiff's dual numbers as states a trajectory reads between (RecursiveArrayTools has an extension of this name for it too).
# Neither package below the solver owns the pair: the trait's owner declares it, in its extension.
module TraitArrayToolsForwardDiffExt
using TraitWorld
using TraitArrayTools: Interpolable
using ForwardDiff: Dual
@implement Interpolable Dual{Tg,V,N} where {Tg,V <: Interpolable,N}
end
