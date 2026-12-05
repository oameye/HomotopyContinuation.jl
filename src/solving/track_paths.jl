## Tracking every start solution of a solve cache: serially, on threads, or (with
## the Distributed extension) on worker processes.

# ── Work units ──────────────────────────────────────────────────────────────
#
# A work unit is the whole path-tracking problem as plain data: `builder()` makes
# one worker state per task, `work(state, i)` tracks path `i` with it, and
# `result_type(work)` names what that returns. Every executor runs the same unit
# through `map_paths`, and the Distributed extension ships it to each worker
# process once.

struct TrackWork{B}
    builder::B
    starts::Vector{Vector{ComplexF64}}
end

(w::TrackWork)(state, i::Int)::PathResult = track_path!(state, w.starts[i], i)

result_type(::TrackWork) = PathResult

struct PolyhedralWork{B}
    builder::B
    starts::Vector{Tuple{MixedSubdivisions.MixedCell, Vector{ComplexF64}}}
    support::Vector{Matrix{Int32}}
    lifting::Vector{Vector{Int32}}
end

function (w::PolyhedralWork)(state, i::Int)::PathResult
    cell, x₀ = w.starts[i]
    return track_polyhedral_path!(state, w.support, w.lifting, cell, x₀, i)
end

result_type(::PolyhedralWork) = PathResult

"""
    PathSolveCache{E}

The solve caches that track a fixed list of start solutions with executor `E`.
Each holds a [`WorkerPool`](@ref) whose first state the lazy
[`ResultIterator`](@ref) uses, and `path_work(cache)` names the work unit.
"""
const PathSolveCache{E} = Union{SolveCache{E}, PolyhedralSolveCache{E}, WorkerSolveCache{E}}

path_work(cache::Union{SolveCache, WorkerSolveCache}) =
    TrackWork(cache.pool.builder, cache.start_solutions)
path_work(cache::PolyhedralSolveCache) = PolyhedralWork(
    cache.pool.builder, cache.start_solutions, cache.support, cache.lifting,
)

cache_excess_checkers(cache::Union{SolveCache, PolyhedralSolveCache})::ExcessCheckers =
    cache.excess_checkers
# The subspace routes never square up, so they carry nothing to re-check.
cache_excess_checkers(::WorkerSolveCache)::ExcessCheckers = ExcessCheckers()

function track_all_paths(cache::PathSolveCache, progress)::Result
    prs = map_paths(
        cache.executor, cache.pool, path_work(cache), 1:length(cache.start_solutions),
        path_report(progress), cache.early_stop,
    )
    # `tracked_paths` is what ran, which is what `nfailed` is derived from.
    return finalize_result(prs, length(prs), cache.seed, cache_excess_checkers(cache))
end

# ── CommonSolve.solve! ──────────────────────────────────────────────────────

# `solve!` has one other method, CommonSolve's precompile iterator returning
# `nothing`, so a caller whose cache type is not inferred names it as a
# `PathSolveCache` to keep `solve!` inferred as `Result`.
function CommonSolve.solve!(cache::PathSolveCache)::Result
    cache.show_progress && return track_all_paths_with_progress(cache)
    return track_all_paths(cache)
end

@noinline track_all_paths(cache::PathSolveCache)::Result = track_all_paths(cache, NoProgress())
@noinline track_all_paths_with_progress(cache::PathSolveCache)::Result =
    track_all_paths(cache, make_progress(length(cache.start_solutions)))
