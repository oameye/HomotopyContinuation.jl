## Multi-process transport for the core `map_paths`.
#
# Paths are handed out as index batches through a channel, so a process that
# draws a run of expensive paths does not hold up the others. Each process runs
# the core loop on its batch with its own worker pool, and each result is stored
# at its index, so the output is independent of the order in which batches come
# back.

transport_workers()::Vector{Int} = Distributed.workers()
transport_myid()::Int = Distributed.myid()
transport_channel(::Type{T}, n::Int) where {T} =
    Distributed.RemoteChannel(() -> Channel{T}(n))
transport_run(f, pid::Int, args...) = Distributed.remotecall_wait(f, pid, args...)
transport_query(f, pid::Int, args...) = Distributed.remotecall_fetch(f, pid, args...)

# An empty range tells a process it is done; one is queued per process. A sentinel
# keeps termination independent of how the transport reports a closed channel.
const STOP_TOKEN = 1:0

# ── Preconditions ───────────────────────────────────────────────────────────

# `workers()` reports the driver itself when no worker process was started, which
# would run the whole solve here.
function resolve_pids(exec::HCN.DistributedExecutor)::Vector{Int}
    isempty(exec.pids) || return exec.pids
    pids = transport_workers()
    (length(pids) == 1 && only(pids) == transport_myid()) && throw(
        ArgumentError(
            "`DistributedExecutor` found no processes to track on. Start some " *
                "with `Distributed.addprocs(n)`, or name them with `pids`.",
        ),
    )
    return pids
end

function check_pids(pids::Vector{Int})::Nothing
    id = Base.PkgId(HCN)
    me = transport_myid()
    for pid in pids
        pid == me && continue
        transport_query(Base.root_module_exists, pid, id) || throw(
            ArgumentError(
                "process $pid does not have HomotopyContinuation loaded. Run " *
                    "`@everywhere using HomotopyContinuation` before solving " *
                    "with `DistributedExecutor`.",
            ),
        )
    end
    return nothing
end

# `tasks_per_process == 0` resolves on each process, so it is asked once.
function task_counts(exec::HCN.DistributedExecutor, pids::Vector{Int})::Vector{Int}
    exec.tasks_per_process > 0 && return fill(exec.tasks_per_process, length(pids))
    return [transport_query(Threads.nthreads, pid) for pid in pids]
end

# Enough batches per process that a run of expensive paths cannot hold up the
# solve, but never fewer paths than a process has tasks.
function batch_size(exec::HCN.DistributedExecutor, n::Int, ntasks::Vector{Int})::Int
    exec.batch_size > 0 && return exec.batch_size
    nprocs = length(ntasks)
    return max(cld(n, 8 * nprocs), min(maximum(ntasks), cld(n, nprocs)))
end

# `@sync` wraps a worker failure in nested task/capture layers; report the error
# the user's system actually threw.
function root_cause(e)
    e isa TaskFailedException && return root_cause(e.task.exception)
    e isa CompositeException &&
        !isempty(e.exceptions) && return root_cause(e.exceptions[1])
    e isa Distributed.RemoteException && return root_cause(e.captured)
    e isa CapturedException && return root_cause(e.ex)
    return e
end

# ── Worker side ─────────────────────────────────────────────────────────────

# One long-lived call per process. Only this task touches the channels. The pool
# is built on the first batch and kept across batches, since a state carries
# fresh interpreter tapes and, under a compiled mode, freshly generated code. A
# stop is checked before each take, so a batch once taken is always tracked. A
# batch whose work throws still sends the results below the failing position,
# because a stop among them makes the failure one the inline loop never reaches.
function run_batches(
        work::W, jobs::Distributed.RemoteChannel, out::Distributed.RemoteChannel,
        ntasks::Int, stopflag::Distributed.RemoteChannel,
    )::Nothing where {W}
    isready(stopflag) && return nothing
    batch = take!(jobs)
    isempty(batch) && return nothing
    state = work.builder()
    pool = HCN.WorkerPool{typeof(state)}(work.builder, state)
    while !isempty(batch)
        rs = try
            HCN.map_paths(ntasks, pool, work, batch, HCN.NoReport(), HCN.NoStop())
        catch
            below = results_below_failure(pool, work, batch)
            isempty(below) || put!(out, (first(batch):(first(batch) + length(below) - 1), below))
            rethrow()
        end
        put!(out, (batch, rs))
        isready(stopflag) && break
        batch = take!(jobs)
    end
    return nothing
end

# Paths are deterministic, so tracking the batch again in order stops at its
# smallest failing position.
function results_below_failure(
        pool::HCN.WorkerPool, work::W, batch::UnitRange{Int},
    )::Vector{R} where {R, W <: HCN.PathWork{R}}
    below = R[]
    try
        for i in batch
            push!(below, only(HCN.map_paths(1, pool, work, i:i, HCN.NoReport(), HCN.NoStop())))
        end
    catch
    end
    return below
end

# ── Driver ──────────────────────────────────────────────────────────────────

# The stop is applied here, so a user callback never crosses to a worker process.
# Batches are taken in increasing order, so once the stop position is known every
# batch below it has been taken, and the driver waits for exactly those. The
# driver's own pool is not used: each process builds one from `work.builder`.
function HCN.map_paths(
        exec::HCN.DistributedExecutor, ::HCN.WorkerPool, work::W, idxs::UnitRange{Int},
        report::P, stop::S,
    ) where {R, W <: HCN.PathWork{R}, P, S}
    n = length(idxs)
    results = Vector{R}(undef, n)
    n == 0 && return results

    pids = resolve_pids(exec)
    check_pids(pids)
    ntasks = task_counts(exec, pids)
    bs = batch_size(exec, n, ntasks)
    n_batches = cld(n, bs)
    # Receiving a work unit rebuilds the system's evaluator, so a process that
    # could only draw a stop token is left out.
    if n_batches < length(pids)
        pids = pids[1:n_batches]
        ntasks = ntasks[1:n_batches]
    end

    jobs = transport_channel(UnitRange{Int}, n_batches + length(pids))
    out = transport_channel(Tuple{UnitRange{Int}, Vector{R}}, n_batches)
    # One slot for the driver and one per process, so no `put!` can block.
    stopflag = transport_channel(Bool, 1 + length(pids))
    stop_at = n + 1
    try
        for j in 1:n_batches
            put!(jobs, idxs[((j - 1) * bs + 1):min(j * bs, n)])
        end
        for _ in pids
            put!(jobs, STOP_TOKEN)
        end

        tracking = @async begin
            try
                @sync for (k, pid) in enumerate(pids)
                    @async try
                        transport_run(run_batches, pid, work, jobs, out, ntasks[k], stopflag)
                    catch
                        # The other processes take no further batch.
                        put!(stopflag, true)
                        rethrow()
                    end
                end
            finally
                # Finished or failed, unblock the collector below.
                close(out)
            end
        end

        received = falses(n_batches)
        prefix = 0
        need = n_batches
        try
            while prefix < need
                batch, rs = take!(out)
                first_k = first(batch) - first(idxs) + 1
                copyto!(results, first_k, rs, 1, length(rs))
                for (m, r) in enumerate(rs)
                    k = first_k + m - 1
                    k < stop_at || break
                    if HCN.stops_after(stop, r)
                        stop_at = k
                        need = fld1(k, bs)
                        isready(stopflag) || put!(stopflag, true)
                    end
                end
                # A batch cut short by a failure counts only if the stop is in it.
                last_k = min(first_k + bs - 1, n)
                received[fld1(first_k, bs)] =
                    first_k + length(rs) - 1 >= min(last_k, stop_at)
                # Reported in position order once every batch below has arrived,
                # so a path above the final stop is never reported.
                while prefix < n_batches && received[prefix + 1]
                    prefix += 1
                    for k in ((prefix - 1) * bs + 1):min(prefix * bs, n, stop_at)
                        report(idxs[k], results[k])
                    end
                end
            end
        catch e
            e isa InvalidStateException || rethrow()
        end

        # A failure in a needed batch leaves it unreceived; surface it rather
        # than the gap. A failure above the stop position is one the inline loop
        # never reaches.
        try
            wait(tracking)
        catch e
            prefix >= need || throw(root_cause(e))
        end
        prefix >= need || error(
            "distributed tracking returned $prefix of $need batches",
        )
    finally
        # A stop or a failure leaves batches queued; drop them instead of waiting
        # for the finalizer.
        close(jobs)
    end
    return resize!(results, min(stop_at, n))
end
