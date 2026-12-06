"""
    AbstractExecutor

Supertype of the executors that decide where paths are tracked: [`Serial`](@ref),
[`Threaded`](@ref) and [`DistributedExecutor`](@ref). Every executor returns the
same results for one seeded problem.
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

Execute path tracking in parallel on `ntasks` tasks.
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

# Only `Threaded` states a local task count; any other executor distributes elsewhere.
local_ntasks(::Serial)::Int = 1
local_ntasks(exec::Threaded)::Int = exec.ntasks
local_ntasks(::AbstractExecutor)::Int = Threads.nthreads()

"""
    DistributedExecutor(pids = Int[]; ntasks = typemax(Int), batch_size = typemax(Int))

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

Work items are handed out in batches through a channel, so a process that draws
a run of expensive items does not hold up the others. Each result is stored at
its global index, so the returned [`Result`](@ref) is identical to the one
[`Serial`](@ref) produces.

`pids` are the processes to track on. Empty means `Distributed.workers()`,
resolved when the solve starts rather than when the executor is built; if no
worker process was started the solve errors instead of running on the driver.
Naming the driver in `pids` is allowed.

## Options

* `ntasks = typemax(Int)`: the most tasks each process runs, as for
  [`Threaded`](@ref); each process runs `min(ntasks, Threads.nthreads())` with
  its own thread count, which only that process knows. The default runs one task
  per thread. At least `1`.
* `batch_size = typemax(Int)`: the most work items per message to a process, on
  every route: paths for a solve, queries for [`membership`](@ref), loops for
  [`Monodromy`](@ref). A batch holds
  `min(batch_size, max(cld(n, 8p), min(t, cld(n, p))))` items, for `n` items,
  `p` processes and at most `t` tasks on a process: at least eight batches per
  process, but never fewer items than a process has tasks. The default sets no
  further bound. At least `1`.

[`Monodromy`](@ref) is scheduled differently: the calling process keeps the job
queue, the deduplication and the trace test, and hands out the loops in rounds
of four per task, each round in batches as above. A round is admitted in job
order before the next is sent, which also bounds how many loops still run after
a stopping criterion is met.
"""
struct DistributedExecutor <: AbstractExecutor
    pids::Vector{Int}
    ntasks::Int
    batch_size::Int
    function DistributedExecutor(
            pids::AbstractVector{<:Integer} = Int[];
            ntasks::Int = typemax(Int),
            batch_size::Int = typemax(Int),
        )
        check_option(ntasks >= 1, :ntasks, ntasks, "at least 1")
        check_option(batch_size >= 1, :batch_size, batch_size, "at least 1")
        return new(Vector{Int}(pids), ntasks, batch_size)
    end
end

Base.show(io::IO, exec::Serial) = show_call(io, exec, Serial())
Base.show(io::IO, exec::Threaded) = show_call(io, exec, Threaded(), 1)
Base.show(io::IO, exec::DistributedExecutor) =
    show_call(io, exec, DistributedExecutor(), 1)

# An extension method that overwrites a method cannot be precompiled, so these
# untyped fallbacks are strictly less specific than the extension's.
@noinline function distributed_ext_missing()
    throw(
        ArgumentError(
            "`DistributedExecutor` needs the Distributed extension. Run " *
                "`using Distributed` (and `@everywhere using " *
                "HomotopyContinuation` on the worker processes).",
        ),
    )
end
