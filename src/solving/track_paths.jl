## Tracking every start solution of a solve cache: serially, on threads, or (with
## the Distributed extension) on worker processes.

# Every executor runs a cache's work unit through `map_paths`, and the
# Distributed extension ships it to each worker process once.

function track_all_paths(cache::SolveCache, progress)::Result
    prs = map_paths(
        cache.executor, cache.workers, cache.plan, 1:length(cache.plan.starts),
        path_report(progress), cache.early_stop,
    )
    # `tracked_paths` is what ran, which is what `nfailed` is derived from.
    return finalize_result(prs, length(prs), cache.plan.seed, cache.plan.excess_checkers)
end

# ── CommonSolve.solve! ──────────────────────────────────────────────────────

# `solve!` has one other method, CommonSolve's precompile iterator returning
# `nothing`, so a caller whose cache type is not inferred names it as a
# `SolveCache` to keep `solve!` inferred as `Result`.
function CommonSolve.solve!(cache::SolveCache)::Result
    cache.show_progress && return track_all_paths_with_progress(cache)
    return track_all_paths(cache)
end

@noinline track_all_paths(cache::SolveCache)::Result = track_all_paths(cache, NoProgress())
@noinline track_all_paths_with_progress(cache::SolveCache)::Result =
    track_all_paths(cache, make_progress(length(cache.plan.starts)))
