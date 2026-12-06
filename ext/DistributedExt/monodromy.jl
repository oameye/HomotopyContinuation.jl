## Multi-process monodromy.
#
# Only loop tracking is handed out. The driver runs the core monodromy loop, which
# keeps the queue, the stored solutions, the trace and the statistics, and admits
# every result in job order. Each process builds its worker pool once per run and
# keeps it across rounds, since a state carries fresh interpreter tapes and, under
# a compiled mode, freshly generated code. A round is the unclaimed part of the
# queue, up to a few jobs per task, and travels as index-offset batches; an empty
# batch is the stop token. A handoff costs about as much as tracking a loop, so
# the queue is not fed to the processes job by job.

"""
    LoopRounds{P}

The loop trackers of one distributed monodromy run: the channels to the
processes that track loops based at a `P`, and the task count of each process.
"""
struct LoopRounds{P}
    exec::HCN.DistributedExecutor
    jobs::Distributed.RemoteChannel{Channel{Tuple{Int, Vector{HCN.MonodromyJob{P}}}}}
    out::Distributed.RemoteChannel{Channel{Tuple{Int, Vector{HCN.MonodromyJobResult}}}}
    ntasks::Vector{Int}
end

# Jobs tracked per task in one round.
const LOOPS_PER_TASK = 4

# ── Worker side ─────────────────────────────────────────────────────────────

function serve_loop_rounds(
        work::HCN.LoopWork, jobs::Distributed.RemoteChannel,
        out::Distributed.RemoteChannel, ntasks::Int,
    )::Nothing
    offset, batch = take!(jobs)
    isempty(batch) && return nothing
    pool = HCN.WorkerPool([HCN.path_worker(work)])
    while !isempty(batch)
        tracked = Vector{HCN.MonodromyJobResult}(undef, length(batch))
        below = Ref(0)
        try
            HCN.map_queue!(
                ntasks, pool, work, batch, (_, k, r) -> (tracked[k] = r; below[] = k; false),
            )
        catch
            # The queue admits every position below a failure, and a stop among
            # them makes the failure one the inline loop never reaches.
            below[] > 0 && put!(out, (offset, tracked[1:below[]]))
            rethrow()
        end
        put!(out, (offset, tracked))
        offset, batch = take!(jobs)
    end
    return nothing
end

# ── Driver ──────────────────────────────────────────────────────────────────

# Returns how many leading jobs were tracked. A failed process closes the
# channels, and the results it sent below its failure are still drained.
function track_round!(
        tracked::Vector{HCN.MonodromyJobResult}, rounds::LoopRounds{P},
        jobs::Vector{HCN.MonodromyJob{P}},
    )::Int where {P}
    n = length(jobs)
    resize!(tracked, n)
    received = falses(n)
    bs = batch_size(rounds.exec, n, rounds.ntasks)
    try
        nbatches = 0
        for lo in 1:bs:n
            put!(rounds.jobs, (lo - 1, jobs[lo:min(lo + bs - 1, n)]))
            nbatches += 1
        end
        for _ in 1:nbatches
            offset, rs = take!(rounds.out)
            copyto!(tracked, offset + 1, rs, 1, length(rs))
            received[(offset + 1):(offset + length(rs))] .= true
        end
    catch e
        e isa InvalidStateException || rethrow()
    end
    prefix = 0
    while prefix < n && received[prefix + 1]
        prefix += 1
    end
    return prefix
end

# The rounds admit with the driver's own worker state, which tracks nothing else.
function HCN.map_queue!(
        rounds::LoopRounds{P}, pool::HCN.WorkerPool, work::HCN.LoopWork,
        jobs::Vector{HCN.MonodromyJob{P}}, admit::A,
    )::Nothing where {P, A}
    round = LOOPS_PER_TASK * sum(rounds.ntasks)
    tracked = HCN.MonodromyJobResult[]
    @lock pool.lock begin
        state = pool.states[1]
        k = 0
        while k < length(jobs)
            m = min(round, length(jobs) - k)
            prefix = track_round!(tracked, rounds, jobs[(k + 1):(k + m)])
            for i in 1:prefix
                k += 1
                admit(state, k, tracked[i])::Bool && return nothing
            end
            prefix < m && throw(InvalidStateException("a loop-tracking process failed", :closed))
        end
    end
    return nothing
end

function HCN.with_loop_trackers(
        f::F, exec::HCN.DistributedExecutor,
        work::HCN.LoopWork{HCN.MonodromyBuilder{S, P}},
    ) where {F, S, P}
    pids = resolve_pids(exec)
    check_pids(pids)
    # The driver needs the exact count to size the rounds.
    ntasks = task_counts(exec, pids)
    JobT = Vector{HCN.MonodromyJob{P}}
    jobs = transport_channel(Tuple{Int, JobT}, typemax(Int))
    out = transport_channel(Tuple{Int, Vector{HCN.MonodromyJobResult}}, typemax(Int))
    # The first failure, in the order the processes failed; the others follow from
    # the channels it closed.
    failures = Exception[]
    try
        tracking = @async begin
            try
                @sync for (k, pid) in enumerate(pids)
                    @async try
                        transport_run(
                            serve_loop_rounds, pid, work, jobs, out, ntasks[k],
                        )
                    catch e
                        push!(failures, e)
                        # A failed or lost process unblocks the driver and, by
                        # closing the job channel, every other process.
                        close(out)
                        close(jobs)
                        rethrow()
                    end
                end
            finally
                # Finished or failed, unblock the driver.
                close(out)
            end
        end

        retcode = try
            f(LoopRounds{P}(exec, jobs, out, ntasks))
        catch e
            # A closed channel: a process failed and `tracking` has its error.
            e isa InvalidStateException || rethrow()
            close(jobs)
            try
                wait(tracking)
            catch
                throw(root_cause(first(failures)))
            end
            rethrow()
        end
        # The run is complete, so a process that failed above the stop, or while
        # the stop tokens go out, changes nothing.
        try
            for _ in pids
                put!(jobs, (0, JobT()))
            end
        catch e
            e isa InvalidStateException || rethrow()
        end
        try
            wait(tracking)
        catch e
            e isa InterruptException && rethrow()
        end
        return retcode
    finally
        close(jobs)
    end
end
