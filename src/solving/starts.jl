# Defined here, before its iteration methods, because `StartsLike` names it.

"""
    ResultIterator

Lazily track the paths of a run, yielding one [`PathResult`](@ref) per selected
start solution. `HC.init` builds one that selects every start solution;
[`restrict`](@ref) and [`select_paths`](@ref) narrow the selection, and
`HC.solve!` tracks every selected path at once.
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

# The algorithms whose run is a set of independent paths, which a `ResultIterator`
# hands out one at a time.
const PathsAlgorithm = Union{TotalDegree, Polyhedral, Continuation}

@noinline function unsupported_paths_algorithm(verb::String, alg::AbstractAlgorithm)
    Base.@nospecialize alg
    throw(
        ArgumentError(
            "`$verb` takes a `TotalDegree`, `Polyhedral` or `Continuation`, got " *
                "`$(nameof(typeof(alg)))`; use `solve` for every other algorithm.",
        ),
    )
end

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
