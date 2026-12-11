function track_all_paths(cache::SolveCache, progress)::Result
    prs = map_paths(
        cache.executor, cache.workers, cache.plan, 1:length(cache.plan.starts),
        path_report(progress), cache.early_stop,
    )
    # `tracked_paths` is what ran, which is what `statistics(r).failed` is derived from.
    return finalize_result(prs, length(prs), cache.plan.seed, cache.plan.excess_checkers)
end

# `solve!` has one other method, CommonSolve's precompile iterator returning
# `nothing`, so a caller with an uninferred cache annotates it as `SolveCache`.
function CommonSolve.solve!(cache::SolveCache)::Result
    cache.show_progress && return track_all_paths_with_progress(cache)
    return track_all_paths(cache)
end

@noinline track_all_paths(cache::SolveCache)::Result = track_all_paths(cache, NoProgress())
@noinline track_all_paths_with_progress(cache::SolveCache)::Result =
    track_all_paths(cache, make_progress(length(cache.plan.starts)))
