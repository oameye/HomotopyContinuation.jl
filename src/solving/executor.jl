## Executor types — control how paths are distributed across threads/workers.

"""
    AbstractExecutor

Abstract supertype for path-tracking execution strategies.
Subtypes dispatch `CommonSolve.solve!` to different implementations.
"""
abstract type AbstractExecutor end

"""
    Serial()

Execute path tracking sequentially in a single task.
Useful for debugging and reproducibility.
"""
struct Serial <: AbstractExecutor end

"""
    Threaded(ntasks = Threads.nthreads())

Execute path tracking in parallel using `ntasks` tasks via OhMyThreads.jl.
Each task gets its own worker state, built from the work unit.

`ntasks` is between `1` and `Threads.nthreads()`. Path tracking is CPU-bound, so
extra tasks would waste memory (each holds a full worker state) with no
throughput gain.
"""
struct Threaded <: AbstractExecutor
    ntasks::Int
    function Threaded(ntasks::Int = Threads.nthreads())
        check_option(
            1 <= ntasks <= Threads.nthreads(), :ntasks, ntasks,
            "between 1 and Threads.nthreads() = $(Threads.nthreads())",
        )
        return new(ntasks)
    end
end

# Whether an executor asks for more than one task. Used where a route chooses
# between a task fan-out and a plain loop, so `Threaded(1)` takes the plain one.
wants_tasks(::Serial)::Bool = false
wants_tasks(exec::Threaded)::Bool = exec.ntasks > 1
wants_tasks(::AbstractExecutor)::Bool = true

# Tasks a fan-out inside the calling process should use. Only `Threaded` states a
# count; any other executor distributes elsewhere and leaves the local pool.
local_ntasks(::Serial)::Int = 1
local_ntasks(exec::Threaded)::Int = exec.ntasks
local_ntasks(::AbstractExecutor)::Int = Threads.nthreads()

"""
    DistributedExecutor(pids = Int[]; tasks_per_process = 0, batch_size = 0)

Execute path tracking across several Julia processes, each process internally
threaded. Requires `Distributed`:

```julia
using Distributed
addprocs(4)
@everywhere using HomotopyContinuation
solve(F, TotalDegree(), DistributedExecutor())
```

Every process must have `HomotopyContinuation` loaded, hence the
`@everywhere`.

Paths are handed out in batches through a channel, so a process that draws a
run of expensive paths does not hold up the others. Each result is stored at its
global path index, so the returned [`Result`](@ref) is identical to the one
[`Serial`](@ref) produces.

`pids` are the processes to track on. Empty means `Distributed.workers()`,
resolved when the solve starts rather than when the executor is built; if no
worker process was started the solve errors instead of running on the driver.
Naming the driver in `pids` is allowed.

## Options

* `tasks_per_process = 0`: tasks each process runs. `0` means that process's
  `Threads.nthreads()`, which the driver cannot know in advance. Non-negative.
* `batch_size = 0`: work items per message to a process, on every route: paths
  for a solve, queries for [`membership`](@ref), loops for [`Monodromy`](@ref).
  `0` picks a size from the item count, the process count and the task count;
  monodromy generates its loops as solutions are found, so there the count is
  unknown and `0` means 8. Non-negative.

[`Monodromy`](@ref) is scheduled differently: the calling process keeps the job
queue, the deduplication and the trace test, and keeps two batches per task in
flight, which also bounds how many loops still run after a stopping criterion is
met.
"""
struct DistributedExecutor <: AbstractExecutor
    pids::Vector{Int}
    tasks_per_process::Int
    batch_size::Int
    function DistributedExecutor(
            pids::AbstractVector{<:Integer} = Int[];
            tasks_per_process::Int = 0,
            batch_size::Int = 0,
        )
        check_option(
            tasks_per_process >= 0, :tasks_per_process, tasks_per_process,
            "non-negative",
        )
        check_option(batch_size >= 0, :batch_size, batch_size, "non-negative")
        return new(Vector{Int}(pids), tasks_per_process, batch_size)
    end
end

# Hooks the Distributed extension fills in. A method the extension overwrites
# cannot be precompiled, while these untyped fallbacks are strictly less specific
# than the extension's, so both coexist.
@noinline function distributed_ext_missing()
    throw(
        ArgumentError(
            "`DistributedExecutor` needs the Distributed extension. Run " *
                "`using Distributed` (and `@everywhere using " *
                "HomotopyContinuation` on the worker processes).",
        ),
    )
end

function distributed_monodromy_solve!(executor, MS, results, seed, progress)
    Base.@nospecialize executor MS results seed progress
    return distributed_ext_missing()
end
