## The distributed sweep: its work unit, progress reporter and driver.

# ── Sweep work unit ─────────────────────────────────────────────────────────
#
# The solve routes use the work units in `track_paths.jl` through the core
# `map_paths`; a sweep adds the target to the path index.

# A sweep walks the (target, path) product in target-major order, so a task
# retargets only when it crosses a target boundary. The state has to remember
# which target it currently holds, which the tracking state itself does not.
mutable struct SweepState{W}
    const worker::W
    targeted::Int
end

struct SweepBuilder{B}
    builder::B
end

(b::SweepBuilder)() = SweepState(b.builder(), 0)

HCN.builds_independent_workers(b::SweepBuilder)::Bool =
    HCN.builds_independent_workers(b.builder)

struct SweepWork{B, Q}
    builder::SweepBuilder{B}
    starts::Vector{Vector{ComplexF64}}
    qs::Vector{Q}
    npaths::Int
end

function (w::SweepWork)(state::SweepState, f::Int)::HCN.PathResult
    k, i = fldmod1(f, w.npaths)
    if state.targeted != k
        HCN.retarget!(state.worker, w.qs[k])
        state.targeted = k
    end
    return HCN.track_path!(state.worker, w.starts[i], i)
end

HCN.result_type(::SweepWork) = HCN.PathResult

# ── Progress reporter ───────────────────────────────────────────────────────
#
# Called once per admitted path, only from the driver's collector loop, so the
# counters need no locking. A target's paths can straddle a batch boundary, so
# no single batch is guaranteed to close it; count down per target and report a
# target as solved by whichever path is its last.
mutable struct SweepReport{P}
    const progress::P
    const remaining::Vector{Int}
    const npaths::Int
    tracked::Int
    solved::Int
end

SweepReport(progress::P, n_targets::Int, npaths::Int) where {P} =
    SweepReport{P}(progress, fill(npaths, n_targets), npaths, 0, 0)

function (r::SweepReport)(f::Int, ::HCN.PathResult)::Nothing
    k = fld1(f, r.npaths)
    r.tracked += 1
    r.remaining[k] -= 1
    iszero(r.remaining[k]) && (r.solved += 1)
    HCN.update_many_progress!(r.progress, r.solved, r.tracked)
    return nothing
end

sweep_report(::HCN.NoProgress, ::Int, ::Int) = HCN.NoReport()
sweep_report(progress, n_targets::Int, npaths::Int) =
    SweepReport(progress, n_targets, npaths)

# ── Many-target sweeps ──────────────────────────────────────────────────────

# As in the threaded sweep, every target is tracked before any is transformed:
# it is the (target, path) product that gets batched.
function HCN.distributed_sweep_entries(
        cache::HCN.WorkerSolveCache{HCN.DistributedExecutor},
        targets::AbstractVector, idxs::Vector, first_q,
        transform_result::TR, transform_parameters::TP, progress,
    ) where {TR, TP}
    qs = [
        k == 1 ? first_q : transform_parameters(targets[idxs[k]])
            for k in eachindex(idxs)
    ]
    results = sweep_results_distributed(cache, qs, progress)
    out = HCN.entry_vector(
        transform_result(results[1], targets[idxs[1]]), length(results),
    )
    for k in 2:length(results)
        out[k] = transform_result(results[k], targets[idxs[k]])
    end
    return out
end

function sweep_results_distributed(
        cache::HCN.WorkerSolveCache{HCN.DistributedExecutor},
        qs::Vector{Q}, progress,
    )::Vector{HCN.Result} where {Q}
    starts = cache.start_solutions
    seed = cache.seed
    np = length(starts)
    n_targets = length(qs)

    work = SweepWork(SweepBuilder(cache.pool.builder), starts, qs, np)
    report = sweep_report(progress, n_targets, np)
    pool = HCN.WorkerPool{SweepState{HCN.PathWorker}}(work.builder)
    flat = HCN.map_paths(
        cache.executor, pool, work, 1:(n_targets * np), report, HCN.NoStop(),
    )

    prs = [Vector{HCN.PathResult}(undef, np) for _ in 1:n_targets]
    for f in eachindex(flat)
        k, i = fldmod1(f, np)
        prs[k][i] = flat[f]
    end
    return [HCN.finalize_result(prs[k], np, seed, HCN.ExcessCheckers()) for k in 1:n_targets]
end
