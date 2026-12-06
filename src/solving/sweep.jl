## Many-target sweeps: solve the same start solutions against a sequence of
## target parameters or target subspaces.
#
# One homotopy is built and retargeted per target (`target_parameters!` through
# the concrete handle stored in the worker state), so N targets cost one
# construction, not N. Threading runs over the (target, path) product so that a
# sweep with fewer targets than tasks still saturates the machine; each task owns
# its own worker state and retargets it when it crosses a target boundary.
#
# `transform_parameters(q)` and `transform_result(result, q)` are applied exactly
# once per target: the caller passes the already-transformed first target in as
# `first_q`. `transform_result` receives the untransformed `q`.

# `target_parameters!` copies into a fixed-length buffer, so a short target would
# silently leave stale values behind; check the length on every retarget.
function retarget!(
        ws::AmbientWorkerState{ParameterHomotopy}, q::AbstractVector{<:Number},
    )::Nothing
    np = length(ws.homotopy.target_p)
    length(q) == np || throw(
        ArgumentError(
            "Every target must have length $np (the number of parameters), got " *
                "$(length(q)).",
        ),
    )
    target_parameters!(ws.homotopy, q)
    return nothing
end
# The start subspace of the homotopy being retargeted; for a projective extrinsic
# problem the subspaces live one wrapper deeper.
subspace_start(H::SubspaceHomotopy)::LinearSubspace{ComplexF64} = H.start
subspace_start(H::AffineChartHomotopy{<:SubspaceHomotopy})::LinearSubspace{ComplexF64} =
    H.homotopy.start

# Every target is retargeted into the same homotopy, so each one must sit in the
# same Grassmannian as the start subspace. A mismatch would otherwise surface as a
# `BoundsError` inside the geodesic, or as a silently different problem.
function retarget_subspace!(H::AbstractHomotopy, q::LinearSubspace)::Nothing
    V = subspace_start(H)
    dim(V) == dim(q) && ambient_dim(V) == ambient_dim(q) || throw(
        ArgumentError(
            "The target subspace has dimension $(dim(q)) in ambient dimension " *
                "$(ambient_dim(q)); expected $(dim(V)) in $(ambient_dim(V)).",
        ),
    )
    target_parameters!(H, q)
    return nothing
end

retarget!(ws::Union{AmbientWorkerState, IntrinsicWorkerState}, q::LinearSubspace)::Nothing =
    retarget_subspace!(ws.homotopy, q)

retarget!(ws::PathWorker, q)::Nothing = retarget!(ws._inner[], q)::Nothing

# ── The (target, path) product ─────────────────────────────────────────────

# A sweep maps over the (target, path) product in target-major order, so a sweep
# with fewer targets than tasks still fills them. A state remembers the target it
# holds and retargets only when a claimed index crosses to another one.
mutable struct SweepState{W}
    const worker::W
    targeted::Int
end

struct SweepBuilder{B}
    builder::B
end

(b::SweepBuilder)() = SweepState(b.builder(), 0)

builds_independent_workers(b::SweepBuilder)::Bool = builds_independent_workers(b.builder)

"""
    SweepWork{B, Q}

The work unit of a [`Sweep`](@ref) block: index `f` of the (target, path) product
tracks start solution `i` towards target `k`, where `(k, i) = fldmod1(f, npaths)`.
`qs` holds the transformed targets `first_target`, `first_target + 1`, ...
"""
struct SweepWork{B, Q} <: PathWork{PathResult}
    builder::SweepBuilder{B}
    starts::Vector{Vector{ComplexF64}}
    qs::Vector{Q}
    npaths::Int
    first_target::Int
end

function (w::SweepWork)(state::SweepState, f::Int)::PathResult
    k, i = fldmod1(f, w.npaths)
    if state.targeted != k
        retarget!(state.worker, w.qs[k - w.first_target + 1])
        state.targeted = k
    end
    return track_path!(state.worker, w.starts[i], i)
end


"""
    SweepReport(progress, n_targets, npaths)

Advances `progress` by one solved target once every path of that target has been
reported, and shows the running target and path counts.
"""
mutable struct SweepReport{P}
    const progress::P
    const remaining::Vector{Int}
    const npaths::Int
    tracked::Int
    solved::Int
end

SweepReport(progress::P, n_targets::Int, npaths::Int) where {P} =
    SweepReport{P}(progress, fill(npaths, n_targets), npaths, 0, 0)

function (r::SweepReport)(f::Int, ::PathResult)::Nothing
    k = fld1(f, r.npaths)
    r.tracked += 1
    r.remaining[k] -= 1
    iszero(r.remaining[k]) && (r.solved += 1)
    update_many_progress!(r.progress, r.solved, r.tracked)
    return nothing
end

# ── Transformed entries: one per target ────────────────────────────────────

# `Serial` transforms each target before it retargets to the next, so only the
# transformed entries are held. Every other executor tracks the whole product in
# one call.
sweep_block(::Serial, ::Int)::Int = 1
sweep_block(::AbstractExecutor, n_targets::Int)::Int = n_targets

# The element type comes from the first entry, so `transform_result` may return
# anything.
function entry_vector(first_entry::T, n::Int)::Vector{T} where {T}
    out = Vector{T}(undef, n)
    out[1] = first_entry
    return out
end

# The transformed targets of a block are built before any of its paths runs, so a
# user closure stays on this task and a randomized one draws in target order.
function track_targets(
        cache::WorkerSolveCache, pool::WorkerPool{SweepState{PathWorker}},
        targets::AbstractVector, idxs::Vector, ks::UnitRange{Int}, first_q,
        transform_parameters::TP, report::P,
    )::Vector{Result} where {TP, P}
    qs = [k == 1 ? first_q : transform_parameters(targets[idxs[k]]) for k in ks]
    np = length(cache.start_solutions)
    work = SweepWork(pool.builder, cache.start_solutions, qs, np, first(ks))
    prs = map_paths(
        cache.executor, pool, work, ((first(ks) - 1) * np + 1):(last(ks) * np),
        report, NoStop(),
    )
    return [
        finalize_result(prs[((j - 1) * np + 1):(j * np)], np, cache.seed, ExcessCheckers())
            for j in eachindex(ks)
    ]
end

# `results` are those of the block `ks`; the entries from `from` on are written.
function transform_entries!(
        out::Vector, results::Vector{Result}, ks::UnitRange{Int}, from::Int,
        targets::AbstractVector, idxs::Vector, transform_result::TR,
    )::Nothing where {TR}
    for k in from:last(ks)
        out[k] = transform_result(results[k - first(ks) + 1], targets[idxs[k]])
    end
    return nothing
end

function sweep_entries(
        cache::WorkerSolveCache, targets::AbstractVector, idxs::Vector, first_q,
        transform_result::TR, transform_parameters::TP, report::P,
    ) where {TR, TP, P}
    n = length(idxs)
    pool = WorkerPool{SweepState{PathWorker}}(
        SweepBuilder(cache.pool.builder), SweepState(cache.pool.states[1], 0),
    )
    block = sweep_block(cache.executor, n)
    ks = 1:min(block, n)
    results = track_targets(
        cache, pool, targets, idxs, ks, first_q, transform_parameters, report,
    )
    out = entry_vector(transform_result(results[1], targets[idxs[1]]), n)
    transform_entries!(out, results, ks, 2, targets, idxs, transform_result)
    for lo in (last(ks) + 1):block:n
        ks = lo:min(lo + block - 1, n)
        results = track_targets(
            cache, pool, targets, idxs, ks, first_q, transform_parameters, report,
        )
        transform_entries!(out, results, ks, first(ks), targets, idxs, transform_result)
    end
    return out
end

# ── Flattened output: the per-target arrays concatenated ────────────────────

function flatten_first(entry::Any)
    entry isa AbstractArray || throw(
        ArgumentError(
            "`flatten_results` requires each entry to be an array, " *
                "got $(typeof(entry)).",
        ),
    )
    return collect(entry)
end

"""
    flatten_results(entries)

Concatenate the array-valued entries a [`Sweep`](@ref) returned into one vector.
A sweep returns one entry per target; every entry must be an array, and an
`ArgumentError` is thrown otherwise.

```julia
entries = solve(F, S₀, p₀, targets, Sweep(; transform_result = (r, p) -> real_solutions(r)))
all_solutions = flatten_results(entries)
```
"""
function flatten_results(entries::AbstractVector)
    isempty(entries) && throw(ArgumentError("No entries to flatten."))
    out = flatten_first(entries[1])
    for k in 2:length(entries)
        append!(out, entries[k])
    end
    return out
end

function run_sweep(
        cache::WorkerSolveCache, targets::AbstractVector, first_q,
        transform_result::TR, transform_parameters::TP,
        show_progress::Bool,
    ) where {TR, TP}
    isempty(targets) && throw(ArgumentError("No targets given."))
    idx = collect(eachindex(targets))
    # The sweep states borrow the cache's first worker state.
    entries = @lock cache.pool.lock if show_progress
        sweep_entries(
            cache, targets, idx, first_q, transform_result, transform_parameters,
            SweepReport(
                make_many_progress(length(targets)), length(targets),
                length(cache.start_solutions),
            ),
        )
    else
        sweep_entries(
            cache, targets, idx, first_q, transform_result, transform_parameters,
            NoReport(),
        )
    end
    return entries
end

# ── Parameter sweep ────────────────────────────────────────────────────────

function init_parameter_sweep(
        F::System, starts, first_target::AbstractVector{<:Number}, exec::E,
        p_start::AbstractVector{<:Number}, alg::Sweep,
    )::WorkerSolveCache{E} where {E <: AbstractExecutor}
    check_square_or_overdetermined(F)
    np = nparameters(F)
    np > 0 || throw(
        ArgumentError(
            "a parameter sweep requires a parametric system, but the " *
                "system has no parameters.",
        ),
    )
    length(p_start) == np || throw(
        ArgumentError(
            "p_start has length $(length(p_start)), but the system has $np parameter(s).",
        ),
    )
    length(first_target) == np || throw(
        ArgumentError("each target must have length $np, the number of parameters."),
    )
    builder = ParameterRetargetBuilder(
        F, Vector{ComplexF64}(p_start), Vector{ComplexF64}(first_target),
        algorithm_tracker_options(alg), algorithm_endgame_options(alg),
    )
    return WorkerSolveCache(
        exec, builder, builder(), start_points(starts), algorithm_seed(alg), algorithm_show_progress(alg),
    )
end

"""
    solve(F::System, starts, p_start, targets::AbstractVector, alg::Sweep, exec = Threaded())
    solve(F::System, starts, L_start::LinearSubspace,
          targets::AbstractVector{<:LinearSubspace}, alg::Sweep, exec = Threaded())

Track `starts` from one start end to every target in `targets`, retargeting a
single homotopy per target. Unlike a single-target [`solve`](@ref), which returns
one [`Result`](@ref), this returns a `Vector` with one entry per target.

See [`Sweep`](@ref) for how each entry is built and how `targets` is read.

# Example
```julia
@polyvar x y a b c
F = System([x^2 + y^2 - 1, a * x + b * y + c]; variables = [x, y], parameters = [a, b, c])
p₀ = randn(ComplexF64, 3)
S₀ = solutions(solve(fix_parameters(F, p₀)))
targets = [rand(3) for _ in 1:100]
solve(F, S₀, p₀, targets, Sweep(; transform_result = (r, p) -> real_solutions(r)))
```
"""
function solve(
        F::System, starts::StartsLike, p_start::AbstractVector{<:Number},
        targets::AbstractVector,
        alg::Sweep,
        exec::AbstractExecutor = Threaded(),
    )
    transform_result = alg.transform_result
    transform_parameters = alg.transform_parameters
    show_progress = algorithm_show_progress(alg)
    isempty(targets) && throw(ArgumentError("No targets given."))
    q_first = transform_parameters(first(targets))
    cache = init_parameter_sweep(F, starts, q_first, exec, p_start, alg)
    return run_sweep(
        cache, targets, q_first, transform_result, transform_parameters,
        show_progress,
    )
end

# ── Subspace sweep ─────────────────────────────────────────────────────────

function solve(
        F::System, starts::StartsLike, L_start::LinearSubspace,
        targets::AbstractVector,
        alg::Sweep,
        exec::AbstractExecutor = Threaded(),
    )
    intrinsic = use_intrinsic(alg.coords, L_start)
    transform_result = alg.transform_result
    transform_parameters = alg.transform_parameters
    show_progress = algorithm_show_progress(alg)
    isempty(targets) && throw(ArgumentError("No targets given."))
    L_first = transform_parameters(first(targets))
    G, points, chart, gamma = subspace_solve_setup(
        F, starts, L_start, L_first, algorithm_seed(alg),
    )
    cache = if intrinsic
        init_intrinsic_subspace(G, points, L_start, L_first, chart, gamma, exec, alg)
    else
        init_extrinsic_subspace(G, points, L_start, L_first, chart, gamma, exec, alg)
    end
    return run_sweep(
        cache, targets, L_first, transform_result, transform_parameters,
        show_progress,
    )
end

# Keywords are declared only so a bad `starts` reports itself rather than tripping
# an "unsupported keyword" MethodError first. Nothing is forwarded.
solve(
    ::System, starts, ::AbstractVector{<:Number}, ::AbstractVector, ::Sweep,
    ::AbstractExecutor = Threaded(),
) = bad_starts(starts)

solve(
    ::System, starts, ::LinearSubspace, ::AbstractVector, ::Sweep,
    ::AbstractExecutor = Threaded(),
) = bad_starts(starts)
