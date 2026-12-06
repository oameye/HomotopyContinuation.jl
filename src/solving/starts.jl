# Defined here, before its iteration methods, because `StartsLike` names it.

"""
    ResultIterator(cache[, mask])

Lazily track the paths of a solve cache, yielding one [`PathResult`](@ref) per
start solution. `mask` selects which start solutions are tracked (all by
default); see [`restrict`](@ref) and [`select_paths`](@ref).

Build one with [`result_iterator`](@ref) rather than from a cache directly.
"""
struct ResultIterator{C}
    cache::C
    mask::BitVector

    function ResultIterator{C}(cache::C, mask::BitVector) where {C}
        n = length(cache.plan.starts)
        length(mask) == n || throw(
            ArgumentError("The mask has length $(length(mask)), expected $n."),
        )
        return new{C}(cache, mask)
    end
end

ResultIterator(cache::C, mask::BitVector) where {C} = ResultIterator{C}(cache, mask)
ResultIterator(cache::C) where {C} =
    ResultIterator{C}(cache, trues(length(cache.plan.starts)))

# A `Result` drops a regular endpoint its clustering merges with a singular one; a
# `ResultIterator` never clusters and keeps it.
const StartsLike = Union{
    AbstractVector{<:AbstractVector{<:Number}}, Result, ResultIterator,
}

# Kept out of `StartsLike` so a flat vector stays an error on the other routes.
const SolutionsLike = Union{StartsLike, AbstractVector{<:Number}}

@noinline function bad_starts(x)
    Base.@nospecialize x
    throw(
        ArgumentError(
            "start solutions must be a vector of solution vectors, a `Result`, or a " *
                "`ResultIterator`, got $(typeof(x)).",
        ),
    )
end
