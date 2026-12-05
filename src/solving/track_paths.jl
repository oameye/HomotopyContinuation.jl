## Tracking every start solution of a solve cache: serially, on threads, or (with
## the Distributed extension) on worker processes.

# Every executor runs a cache's work unit through `map_paths`, and the
# Distributed extension ships it to each worker process once.

"""
    PathSolveCache{E}

The solve caches that track a fixed list of start solutions with executor `E`.
Each holds its work unit as `plan` and the worker states of this process as
`workers`, whose first state the lazy [`ResultIterator`](@ref) uses.
"""
const PathSolveCache{E} = Union{SolveCache{E}, PolyhedralSolveCache{E}, WorkerSolveCache{E}}

cache_excess_checkers(cache::Union{SolveCache, PolyhedralSolveCache})::ExcessCheckers =
    cache.plan.excess_checkers
# The subspace routes never square up, so they carry nothing to re-check.
cache_excess_checkers(::WorkerSolveCache)::ExcessCheckers = ExcessCheckers()

function track_all_paths(cache::PathSolveCache, progress)::Result
    prs = map_paths(
        cache.executor, cache.workers, cache.plan, 1:length(cache.plan.starts),
        path_report(progress), cache.early_stop,
    )
    # `tracked_paths` is what ran, which is what `nfailed` is derived from.
    return finalize_result(prs, length(prs), cache.plan.seed, cache_excess_checkers(cache))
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
    track_all_paths(cache, make_progress(length(cache.plan.starts)))
