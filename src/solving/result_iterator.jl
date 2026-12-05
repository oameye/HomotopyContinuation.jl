## Lazy path tracking: one `PathResult` per iteration step.
#
# A `ResultIterator` holds a solve cache and tracks a path only when iterated,
# so nothing is stored for paths that are never asked for. Iteration is serial
# by construction (the cache's single tracker is reused), and no clustering or
# excess-solution reclassification happens; call `Result(ri)` for those.

# The type itself is in `starts.jl`, which `StartsLike` forces to be compiled
# before every route that takes start solutions.

# ── One path per cache kind ────────────────────────────────────────────────

path_result_at(cache::PathSolveCache, i::Int)::PathResult =
    path_work(cache)(cache.pool.states[1], i)

# ── Iteration ──────────────────────────────────────────────────────────────

Base.eltype(::Type{<:ResultIterator}) = PathResult
# `Base.IteratorSize` needs no method: its fallback is `HasLength()`, which is
# what `length` below provides.
Base.length(ri::ResultIterator)::Int = count(ri.mask)

function Base.iterate(ri::ResultIterator, i::Int = 1)
    j = findnext(ri.mask, i)
    j === nothing && return nothing
    return (path_result_at(ri.cache, j), j + 1)
end

Base.firstindex(::ResultIterator)::Int = 1
Base.lastindex(ri::ResultIterator)::Int = length(ri)

"""
    ri[k]

Track the `k`-th path `ri` selects, and only that one.
"""
function Base.getindex(ri::ResultIterator, k::Int)::PathResult
    1 <= k <= length(ri) || throw(BoundsError(ri, k))
    i = 0
    for _ in 1:k
        i = something(findnext(ri.mask, i + 1))
    end
    return path_result_at(ri.cache, i)
end

# ── Replay across tasks ────────────────────────────────────────────────────
#
# Iterating a `ResultIterator` is serial: it goes through the cache's single
# tracker. Tracking the same paths concurrently needs one worker state per task,
# which is what the cache's builder makes.

# `worker` comes from `path_worker` over the same cache.
path_result_at(cache::PathSolveCache, worker, i::Int)::PathResult =
    path_work(cache)(worker, i)
"""
    replay_ntasks(ri::ResultIterator, exec::AbstractExecutor)

The number of tasks [`foreach_path`](@ref) will use to replay `ri` under `exec`.
One whatever `exec` asks for when the cache's builder cannot hand out independent
workers, which is the case for a cache built around a caller's homotopy: the
alternative is tracking it on several tasks at once. A caller sizing its own
per-task resources reads it from here rather than from `exec`.
"""
replay_ntasks(ri::ResultIterator, exec::AbstractExecutor)::Int =
    builds_independent_workers(ri.cache.pool.builder) ? local_ntasks(exec) : 1

"""
    path_workers(ri::ResultIterator, ntasks::Int)

One worker state per task, ready to be handed to [`foreach_path`](@ref). Building
one clones a system evaluator and an endgame tracker, so a caller that replays `ri`
(or any iterator over the same cache) more than once builds them once here rather
than per pass. `ntasks` is [`replay_ntasks`](@ref).
"""
path_workers(ri::ResultIterator, ntasks::Int) =
    [path_worker(ri.cache) for _ in 1:max(ntasks, 1)]

"""
    foreach_path(f, make_state, ri::ResultIterator, exec::AbstractExecutor)
    foreach_path(f, make_state, ri::ResultIterator, exec, workers)

Track every path `ri` selects and call `f(state, k, path_result)` for each, where
`k` is the path's position in `ri`'s selection. `state` is what `make_state()`
returns, once per task.

The paths are tracked concurrently, so `f` must be thread-safe and must not depend
on the order it is called in. A path result never depends on the task count, which
is [`replay_ntasks`](@ref) rather than whatever `exec` asks for.

`workers` are [`path_workers`](@ref) over the same cache, reused rather than
rebuilt; the task count is then bounded by how many were given.
"""
function foreach_path(
        f::F, make_state::G, ri::ResultIterator, exec::AbstractExecutor,
    )::Nothing where {F, G}
    workers = path_workers(ri, replay_ntasks(ri, exec))
    return foreach_path(f, make_state, ri, exec, workers)
end

function foreach_path(
        f::F, make_state::G, ri::ResultIterator, exec::AbstractExecutor,
        workers::Vector{W},
    )::Nothing where {F, G, W}
    idxs = findall(ri.mask)
    ntasks = min(replay_ntasks(ri, exec), length(workers))
    if ntasks > 1 && length(idxs) > 1
        nt = min(ntasks, length(idxs))
        # A task draws whichever worker is free rather than owning one by index,
        # since `@local` gives no task index to key on.
        pool = Channel{W}(nt)
        for j in 1:nt
            put!(pool, workers[j])
        end
        @tasks for k in eachindex(idxs)
            @set ntasks = nt
            # One `@local` block, not two `@local` lines: only the first is read.
            @local begin
                worker = take!(pool)
                state = make_state()
            end
            f(state, k, path_result_at(ri.cache, worker, idxs[k]))
        end
        close(pool)
    else
        state = make_state()
        for (k, i) in enumerate(idxs)
            f(state, k, path_result_at(ri.cache, workers[1], i))
        end
    end
    return nothing
end

path_worker(cache::PathSolveCache) = cache.pool.builder()

function Base.show(io::IO, ri::ResultIterator)
    print(
        io, "ResultIterator over ", length(ri), " of ",
        length(ri.cache.start_solutions), " start solutions",
    )
    return
end

# ── Accessors ──────────────────────────────────────────────────────────────

"""
    seed(ri::ResultIterator)

The random seed of the underlying solve.
"""
seed(ri::ResultIterator)::UInt32 = ri.cache.seed

"""
    path_results(ri::ResultIterator)

Track every selected path and collect the results.
"""
path_results(ri::ResultIterator)::Vector{PathResult} = collect(ri)

"""
    start_solutions(ri::ResultIterator)

The start solutions of the underlying solve, including the ones `ri` does not
track. Fresh vectors, so writing to one cannot change what a later `collect`
tracks from.
"""
start_solutions(ri::ResultIterator)::Vector{Vector{ComplexF64}} =
    start_points(ri.cache.start_solutions)

"""
    nstart_solutions(ri::ResultIterator)

The number of start solutions of the underlying solve, including the ones `ri`
does not track. `length(ri)` counts only the paths it does.
"""
nstart_solutions(ri::ResultIterator)::Int = length(ri.mask)

"""
    selection(ri::ResultIterator)

The paths `ri` tracks, as a `BitVector` with one entry per start solution.
"""
selection(ri::ResultIterator)::BitVector = copy(ri.mask)

"""
    selection(f, ri::ResultIterator)

Track every path `ri` selects and record `f(path_result)` as a `BitVector` with
one entry per start solution, `false` for every path `ri` does not track. Pass
it to [`restrict`](@ref) to replay only the paths it selects; use
[`filter`](@ref) instead when the results themselves are wanted.
"""
function selection(f, ri::ResultIterator)::BitVector
    mask = falses(length(ri.mask))
    for i in eachindex(ri.mask)
        ri.mask[i] || continue
        mask[i] = f(path_result_at(ri.cache, i))::Bool
    end
    return mask
end

"""
    restrict(ri::ResultIterator, mask::BitVector)

A [`ResultIterator`](@ref) over the paths `mask` selects, which has one entry
per start solution of `ri`. Nothing is tracked here, and a path `ri` already
skips stays skipped; `mask` usually comes from [`selection`](@ref).
"""
function restrict(ri::ResultIterator, mask::BitVector)::ResultIterator
    length(mask) == length(ri.mask) || throw(
        ArgumentError(
            string(
                "the mask has length ", length(mask), ", but the solve has ",
                length(ri.mask), " start solution(s)",
            ),
        ),
    )
    return ResultIterator(ri.cache, mask .& ri.mask)
end

"""
    filter(f, ri::ResultIterator)

Track every path `ri` selects and keep the results with `f(path_result)`. Use
`Iterators.filter` to keep the tracking lazy, or [`selection`](@ref) to record
which paths passed without keeping their results.
"""
Base.filter(f, ri::ResultIterator)::Vector{PathResult} =
    collect(Iterators.filter(f, ri))

"""
    trace(ri::ResultIterator)

The coordinate-wise sum of the solutions `ri` selects, accumulated one path at a
time so the solutions are never all held at once. A path that does not end at a
finite point contributes nothing.

For a witness set moving along a pencil of parallel slices the trace is affine in
the slice parameter, which is what the trace test exploits.
"""
function trace(ri::ResultIterator)::Vector{ComplexF64}
    t = ComplexF64[]
    started = false
    for r in ri
        if !started
            t = zeros(ComplexF64, length(solution(r)))
            started = true
        end
        isfinite(r) && (t .+= solution(r))
    end
    return t
end

"""
    Result(ri::ResultIterator)

Track every selected path and assemble a full [`Result`](@ref), including
solution clustering and (for an overdetermined system) excess-solution
reclassification.
"""
function Result(ri::ResultIterator)::Result
    prs = collect(ri)
    return finalize_result(prs, length(prs), seed(ri), cache_excess_checkers(ri.cache))
end


# ── Entry points ───────────────────────────────────────────────────────────

"""
    result_iterator(F::System, alg = TotalDegree()) -> ResultIterator
    result_iterator(F::System, L::LinearSubspace, alg = TotalDegree())
    result_iterator(F::System, starts, p_start, p_target, alg = Continuation())
    result_iterator(F::System, starts, L_start::LinearSubspace,
                    L_target::LinearSubspace, alg = Continuation())
    result_iterator(G::System, F::System, starts, alg = Continuation())
    result_iterator(H::AbstractHomotopy, starts, alg = Continuation())

Build a [`ResultIterator`](@ref) for the same problems [`solve`](@ref) accepts,
tracking paths lazily instead of all at once. Iterating is serial, so the
algorithm's `show_progress` is ignored.

A `ResultIterator` may be passed as the start solutions of another `solve` or
`result_iterator`; its successful endpoints are used.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
L = rand_subspace(2; codim = 1)
ri = result_iterator(F, L)
first(ri)                  # tracks exactly one path
real_paths = filter(is_real, ri)

# Record which paths are worth tracking, then replay only those.
keep = selection(is_success, ri)
restrict(ri, keep)
```
"""
result_iterator(F::System, alg::TotalDegree = TotalDegree())::ResultIterator =
    ResultIterator(CommonSolve.init(F, without_progress(alg), Serial()))

result_iterator(F::System, alg::Polyhedral)::ResultIterator =
    ResultIterator(CommonSolve.init(F, without_progress(alg), Serial()))

result_iterator(
    F::System, L::LinearSubspace, alg::TotalDegree = TotalDegree(),
)::ResultIterator = ResultIterator(CommonSolve.init(F, L, without_progress(alg), Serial()))

result_iterator(
    F::System, L::LinearSubspace, alg::Polyhedral,
)::ResultIterator = ResultIterator(CommonSolve.init(F, L, without_progress(alg), Serial()))

result_iterator(
    F::System, starts::StartsLike, p_start::AbstractVector{<:Number},
    p_target::AbstractVector{<:Number}, alg::Continuation = Continuation(),
)::ResultIterator = ResultIterator(
    CommonSolve.init(F, starts, p_start, p_target, without_progress(alg), Serial()),
)

result_iterator(
    G::CloneableSystem, F::CloneableSystem, starts::StartsLike,
    alg::Continuation = Continuation(),
)::ResultIterator = ResultIterator(
    CommonSolve.init(G, F, starts, without_progress(alg), Serial()),
)

result_iterator(
    F::System, starts::StartsLike, L_start::LinearSubspace,
    L_target::LinearSubspace, alg::Continuation = Continuation(),
)::ResultIterator = ResultIterator(
    CommonSolve.init(F, starts, L_start, L_target, without_progress(alg), Serial()),
)

result_iterator(
    H::HomotopyLike, starts::StartsLike, alg::Continuation = Continuation(),
)::ResultIterator = ResultIterator(
    CommonSolve.init(H, starts, without_progress(alg), Serial()),
)

# A `ResultIterator` used as start solutions contributes every successful
# endpoint, tracked on the spot. Singular endpoints are kept, unlike
# `start_points(::Result)`, which goes through `solutions` (nonsingular only).
start_points(ri::ResultIterator)::Vector{Vector{ComplexF64}} =
    [solution(pr) for pr in ri if is_success(pr)]
