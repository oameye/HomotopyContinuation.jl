abstract type PathWork{R} end

# A worker state shares nothing mutable with another; a work whose workers do
# returns `false` from `builds_independent_workers`.
function path_worker end

builds_independent_workers(::PathWork)::Bool = true

# Every use of `states` holds `lock`, so concurrent calls on one pool serialize.
struct WorkerPool{S}
    states::Vector{S}
    lock::ReentrantLock
end

WorkerPool(states::Vector{S}) where {S} = WorkerPool{S}(states, ReentrantLock())
WorkerPool{S}() where {S} = WorkerPool(S[])

function pool_ntasks(ntasks::Int, work::PathWork, n::Int)::Int
    builds_independent_workers(work) || return 1
    return max(min(ntasks, n), 1)
end

# A failed build leaves no undefined slot behind.
function grow!(pool::WorkerPool, work::PathWork, want::Int)::Nothing
    have = length(pool.states)
    have >= want && return nothing
    resize!(pool.states, want)
    try
        if want == have + 1
            pool.states[want] = path_worker(work)
        else
            tasks = Task[Threads.@spawn(build_state!(pool, work, t)) for t in (have + 1):want]
            wait_tasks(tasks)
        end
    catch
        resize!(pool.states, have)
        rethrow()
    end
    return nothing
end

function build_state!(pool::WorkerPool, work::PathWork, t::Int)::Nothing
    pool.states[t] = path_worker(work)
    return nothing
end

# Every task finishes before the call returns, so none still holds a pool state.
# An interrupt calls `cancel()` and is rethrown once every task has finished.
function wait_all(cancel::F, tasks::Vector{Task})::Nothing where {F}
    interrupted = false
    for t in tasks
        while !istaskdone(t)
            try
                wait(t)
            catch e
                e isa InterruptException || break
                interrupted = true
                cancel()
            end
        end
    end
    interrupted && throw(InterruptException())
    return nothing
end

function wait_tasks(tasks::Vector{Task})::Nothing
    wait_all(Returns(nothing), tasks)
    for t in tasks
        istaskfailed(t) && throw(TaskFailedException(t))
    end
    return nothing
end

# `report(i, r)` sees each admitted result once, never concurrently; `stop(r)` is pure.

struct NoReport end

(::NoReport)(::Int, _)::Nothing = nothing

mutable struct PathReport{P}
    const progress::P
    const stats::ProgressStats
    tracked::Int
end

PathReport(progress::P) where {P} = PathReport{P}(progress, ProgressStats(), 0)

function (r::PathReport)(::Int, pr::PathResult)::Nothing
    r.tracked += 1
    update_progress!(r.progress, r.tracked, r.stats, pr)
    return nothing
end

struct StepReport{P}
    progress::P
end

(r::StepReport)(::Int, _)::Nothing = next_progress!(r.progress)

path_report(::NoProgress)::NoReport = NoReport()
path_report(progress::ProgressBar)::PathReport{ProgressBar} = PathReport(progress)

# Results are reported in position order, so a path above the final stop is never
# reported.
mutable struct PathLedger
    const lock::ReentrantLock
    const done::BitVector
    reported::Int
    failed_at::Int
    const failed::Vector{Task}
end

PathLedger(n::Int) = PathLedger(ReentrantLock(), falses(n), 0, n + 1, Task[])

report_done!(
    ::NoReport, ::PathLedger, ::Vector{R}, ::UnitRange{Int}, ::Int, ::Threads.Atomic{Int},
) where {R} = nothing
function report_done!(
        report::P, ledger::PathLedger, results::Vector{R}, idxs::UnitRange{Int}, k::Int,
        stop_at::Threads.Atomic{Int},
    )::Nothing where {P, R}
    @lock ledger.lock begin
        ledger.done[k] = true
        while ledger.reported < min(stop_at[], length(results)) &&
                ledger.done[ledger.reported + 1]
            ledger.reported += 1
            try
                report(idxs[ledger.reported], results[ledger.reported])
            catch
                # The failure belongs to the reported position, whichever task delivered it.
                record_failure!(ledger, ledger.reported)
                Threads.atomic_min!(stop_at, ledger.reported)
                rethrow()
            end
        end
    end
    return nothing
end

function record_failure!(ledger::PathLedger, k::Int)::Nothing
    @lock ledger.lock begin
        if k < ledger.failed_at
            ledger.failed_at = k
            empty!(ledger.failed)
            push!(ledger.failed, current_task())
        end
    end
    return nothing
end

struct NoStop end

(::NoStop)(_)::Bool = false

stops_after(::NoStop, _)::Bool = false
stops_after(::NoStop, ::PathResult)::Bool = false
stops_after(stop::S, r::PathResult) where {S} = is_success(r) && stop(r)::Bool

# Indices are claimed in increasing order, so the computed prefix `idxs[1:k]` up to
# the first stop is the same for every executor and task count.
map_paths(::Serial, pool::WorkerPool, work::W, idxs::UnitRange{Int}, report::P, stop::S) where {W, P, S} =
    map_paths(1, pool, work, idxs, report, stop)
map_paths(exec::Threaded, pool::WorkerPool, work::W, idxs::UnitRange{Int}, report::P, stop::S) where {W, P, S} =
    map_paths(exec.ntasks, pool, work, idxs, report, stop)

function map_paths(::DistributedExecutor, pool, work, idxs, report, stop)
    Base.@nospecialize pool work idxs report stop
    return distributed_ext_missing()
end

function map_paths(
        ntasks::Int, pool::WorkerPool, work::W, idxs::UnitRange{Int}, report::P, stop::S,
    ) where {R, W <: PathWork{R}, P, S}
    n = length(idxs)
    results = Vector{R}(undef, n)
    n == 0 && return results
    return @lock pool.lock map_locked!(results, ntasks, pool, work, idxs, report, stop)
end

function map_locked!(
        results::Vector{R}, ntasks::Int, pool::WorkerPool, work::W, idxs::UnitRange{Int},
        report::P, stop::S,
    )::Vector{R} where {R, W, P, S}
    n = length(idxs)
    nt = pool_ntasks(ntasks, work, n)
    grow!(pool, work, nt)
    nt == 1 && return map_inline!(results, pool.states[1], work, idxs, report, stop)

    counter = Threads.Atomic{Int}(0)
    stop_at = Threads.Atomic{Int}(n + 1)
    ledger = PathLedger(n)
    tasks = Task[
        Threads.@spawn(
            claim_paths!(
                results, pool.states[t], work, idxs, report, stop, counter, stop_at, ledger,
            )
        ) for t in 1:nt
    ]
    wait_all(() -> Threads.atomic_xchg!(stop_at, 0), tasks)
    # A failure above the stop position is one the inline loop never reaches.
    ledger.failed_at <= min(stop_at[], n) && throw(TaskFailedException(only(ledger.failed)))
    return resize!(results, min(stop_at[], n))
end

function map_inline!(
        results::Vector{R}, state::T, work::W, idxs::UnitRange{Int}, report::P, stop::S,
    )::Vector{R} where {R, T, W, P, S}
    for k in eachindex(results, idxs)
        r = work(state, idxs[k])
        results[k] = r
        report(idxs[k], r)
        stops_after(stop, r) && return resize!(results, k)
    end
    return results
end

# `stop_at` only decreases, so a position claimed below its final value is computed.
# A failing position lowers `stop_at` to itself and the positions below still run.
function claim_paths!(
        results::Vector{R}, state::T, work::W, idxs::UnitRange{Int}, report::P, stop::S,
        counter::Threads.Atomic{Int}, stop_at::Threads.Atomic{Int}, ledger::PathLedger,
    )::Nothing where {R, T, W, P, S}
    k = 0
    try
        while true
            k = Threads.atomic_add!(counter, 1) + 1
            k >= stop_at[] && break
            r = work(state, idxs[k])
            results[k] = r
            stops_after(stop, r) && Threads.atomic_min!(stop_at, k)
            report_done!(report, ledger, results, idxs, k, stop_at)
        end
    catch
        record_failure!(ledger, k)
        Threads.atomic_min!(stop_at, k)
        rethrow()
    end
    return nothing
end

# Positions are claimed in increasing order and a task waits while an admission may
# still append, so jobs, admissions and the stop are the same for every executor.
map_queue!(::Serial, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A) where {W, J, A} =
    map_queue!(1, pool, work, jobs, admit)
map_queue!(exec::Threaded, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A) where {W, J, A} =
    map_queue!(exec.ntasks, pool, work, jobs, admit)

# Every field is guarded by `cond`.
mutable struct QueueLedger{R}
    const cond::Threads.Condition
    const results::Vector{R}
    const done::Vector{Bool}
    claimed::Int
    admitted::Int
    stop_at::Int
    failed_at::Int
    const failed::Vector{Task}
end

QueueLedger{R}() where {R} = QueueLedger{R}(
    Threads.Condition(), R[], Bool[], 0, 0, typemax(Int), typemax(Int), Task[],
)

function map_queue!(
        ntasks::Int, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A,
    )::Nothing where {R, W <: PathWork{R}, J, A}
    return @lock pool.lock queue_locked!(ntasks, pool, work, jobs, admit)
end

function queue_locked!(
        ntasks::Int, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A,
    )::Nothing where {R, W <: PathWork{R}, J, A}
    nt = pool_ntasks(ntasks, work, ntasks)
    grow!(pool, work, nt)
    nt == 1 && return queue_inline!(pool.states[1], work, jobs, admit)

    ledger = QueueLedger{R}()
    tasks = Task[
        Threads.@spawn(claim_jobs!(ledger, pool.states[t], work, jobs, admit))
            for t in 1:nt
    ]
    wait_all(() -> stop_queue!(ledger, 0), tasks)
    # A failure above the stop position is one the inline loop never reaches.
    !isempty(ledger.failed) && ledger.failed_at <= ledger.stop_at &&
        throw(TaskFailedException(only(ledger.failed)))
    return nothing
end

function queue_inline!(
        state::T, work::W, jobs::Vector{J}, admit::A,
    )::Nothing where {T, W, J, A}
    k = 0
    while k < length(jobs)
        k += 1
        admit(state, k, work(state, jobs[k]))::Bool && break
    end
    return nothing
end

function stop_queue!(ledger::QueueLedger, k::Int)::Nothing
    @lock ledger.cond begin
        ledger.stop_at = min(ledger.stop_at, k)
        notify(ledger.cond)
    end
    return nothing
end

# Called with `ledger.cond` held.
function fail_queue!(ledger::QueueLedger, k::Int)::Nothing
    if k < ledger.failed_at
        ledger.failed_at = k
        empty!(ledger.failed)
        push!(ledger.failed, current_task())
    end
    ledger.stop_at = min(ledger.stop_at, k)
    notify(ledger.cond)
    return nothing
end

function claim_jobs!(
        ledger::QueueLedger{R}, state::T, work::W, jobs::Vector{J}, admit::A,
    )::Nothing where {R, T, W, J, A}
    k = 0
    try
        while true
            lock(ledger.cond)
            try
                while ledger.claimed < ledger.stop_at - 1 &&
                        ledger.claimed == length(jobs) && ledger.admitted < length(jobs)
                    wait(ledger.cond)
                end
                (ledger.claimed >= ledger.stop_at - 1 || ledger.claimed == length(jobs)) &&
                    return nothing
                ledger.claimed += 1
                k = ledger.claimed
            finally
                unlock(ledger.cond)
            end
            r = work(state, @lock(ledger.cond, jobs[k]))
            @lock ledger.cond deliver!(ledger, state, jobs, admit, k, r)
        end
    catch
        @lock ledger.cond fail_queue!(ledger, k)
        rethrow()
    end
    return nothing
end

# Called with `ledger.cond` held.
function deliver!(
        ledger::QueueLedger{R}, state::T, jobs::Vector{J}, admit::A, k::Int, r::R,
    )::Nothing where {R, T, J, A}
    while length(ledger.done) < length(jobs)
        push!(ledger.done, false)
    end
    length(ledger.results) < length(jobs) && resize!(ledger.results, length(jobs))
    ledger.results[k] = r
    ledger.done[k] = true
    queued = length(jobs)
    # An admission may append to `jobs`; positions past `done` are not done yet.
    while ledger.admitted < min(ledger.stop_at, length(ledger.done)) &&
            ledger.done[ledger.admitted + 1]
        a = ledger.admitted + 1
        ledger.admitted = a
        stop = try
            admit(state, a, ledger.results[a])::Bool
        catch
            fail_queue!(ledger, a)
            rethrow()
        end
        stop && (ledger.stop_at = min(ledger.stop_at, a))
    end
    # This task claims again itself, so one new job wakes one waiter at most.
    if ledger.admitted >= min(ledger.stop_at, length(jobs))
        notify(ledger.cond)
    elseif length(jobs) == queued + 1
        notify(ledger.cond; all = false)
    elseif length(jobs) > queued
        notify(ledger.cond)
    end
    return nothing
end
