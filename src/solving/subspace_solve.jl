## Tracking a set of start solutions from one linear subspace to another.
#
# Two regimes, chosen once at `init` (`dim(V) <= codim(V)`, or forced via
# `intrinsic`):
#   * extrinsic: `[F(x); A(t)x - a(t)]`, tracked in ambient coordinates, so
#     start points and endpoints need no conversion;
#   * intrinsic: `F(A(t)v + a(t))`, tracked in the subspace, so each ambient
#     start point is converted in at t = 1 and each endpoint converted back out
#     at the `t` it was reported at.
# Both regimes report ambient solutions, so `Result` clustering compares ambient
# points.

struct TrackWork{B} <: PathWork{PathResult}
    builder::B
    starts::Vector{Vector{ComplexF64}}
    seed::UInt32
end

path_worker(w::TrackWork) = w.builder()

(w::TrackWork)(state, i::Int)::PathResult = track_path!(state, w.starts[i], i)

"""
    WorkerSolveCache{E}

Solve cache for the routes that keep a concrete homotopy handle beside the
tracker: `workers` holds one independent worker state per task, and the homotopy
inside its first state, which a serial run tracks with, can be retargeted
(`target_parameters!`) between solves.
"""
struct WorkerSolveCache{E <: AbstractExecutor}
    executor::E
    plan::TrackWork{WorkerPathBuilder}
    workers::WorkerPool{PathWorker}
    show_progress::Bool
    early_stop::EarlyStop
end

function WorkerSolveCache(
        exec::E, builder::AbstractPathBuilder, worker,
        starts::Vector{Vector{ComplexF64}}, seed::UInt32, show_progress::Bool,
        early_stop::EarlyStop = NEVER_STOP,
    )::WorkerSolveCache{E} where {E <: AbstractExecutor}
    plan = TrackWork(WorkerPathBuilder(builder), starts, seed)
    pool = WorkerPool([PathWorker(worker)])
    return WorkerSolveCache{E}(exec, plan, pool, show_progress, early_stop)
end

# ── One path ───────────────────────────────────────────────────────────────

# `start_solution` is copied, not aliased: the caller's `starts` vector outlives
# the result and a sweep reuses it for every target.
function track_path!(
        ws::AmbientWorkerState, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    track!(ws.tracker, x₀)
    return PathResult(ws.tracker; path_number = k, start_solution = copy(x₀))
end

function track_path!(
        ws::IntrinsicWorkerState, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    intrinsic_coordinates!(ws.u, ws.homotopy, x₀, complex(1.0))
    track!(ws.tracker, ws.u)
    pr = PathResult(ws.tracker; path_number = k, start_solution = copy(x₀))
    return to_ambient(pr, ws.homotopy)
end

# ── init: subspace to subspace ─────────────────────────────────────────────

# Both subspaces must live in the ambient space of `F` and have the same
# dimension: the geodesic connects two points of one Grassmannian. Without this
# check a mismatch surfaces as a `BoundsError` inside the geodesic (intrinsic) or
# as a silently different problem (extrinsic).
function check_subspace_pair(
        F::System, V::LinearSubspace, W::LinearSubspace,
    )::Nothing
    n = nvariables(F)
    ambient_dim(V) == n && ambient_dim(W) == n || throw(
        ArgumentError(
            "The subspaces live in dimensions $(ambient_dim(V)) and " *
                "$(ambient_dim(W)), but the system has $n variables.",
        ),
    )
    dim(V) == dim(W) || throw(
        ArgumentError(
            "The start subspace has dimension $(dim(V)) and the target subspace " *
                "$(dim(W)); tracking between subspaces requires equal dimensions.",
        ),
    )
    return nothing
end

function check_subspace_square(H::AbstractHomotopy, regime::String)::Nothing
    m, n = size(H)
    m == n || throw(
        ArgumentError(
            "The $regime subspace homotopy has $m equation(s) in $n unknown(s). " *
                "Tracking between subspaces requires a square homotopy; check the " *
                "dimension of the subspaces against the number of equations.",
        ),
    )
    return nothing
end

function init_intrinsic_subspace(
        G::System, starts::Vector{Vector{ComplexF64}},
        L_start::LinearSubspace, L_target::LinearSubspace,
        chart::Vector{ComplexF64}, gamma::ComplexF64,
        exec::E, alg::AbstractAlgorithm,
    )::WorkerSolveCache{E} where {E <: AbstractExecutor}
    tracker_options, endgame_options = algorithm_tracker_options(alg), algorithm_endgame_options(alg)
    builder = IntrinsicSubspaceBuilder(
        G, convert(LinearSubspace{ComplexF64}, L_start),
        convert(LinearSubspace{ComplexF64}, L_target),
        chart, gamma, tracker_options, endgame_options,
    )
    worker = builder()
    check_subspace_square(worker.homotopy, "intrinsic")
    return WorkerSolveCache(
        exec, builder, worker, starts, algorithm_seed(alg), algorithm_show_progress(alg),
        early_stop_callback(alg),
    )
end

# An empty chart means the affine route; a chart wraps the homotopy. The two
# builders are different concrete types.
function init_extrinsic_subspace(
        G::System, starts::Vector{Vector{ComplexF64}},
        L_start::LinearSubspace, L_target::LinearSubspace,
        chart::Vector{ComplexF64}, gamma::ComplexF64,
        exec::E, alg::AbstractAlgorithm,
    )::WorkerSolveCache{E} where {E <: AbstractExecutor}
    tracker_options, endgame_options = algorithm_tracker_options(alg), algorithm_endgame_options(alg)
    V = convert(LinearSubspace{ComplexF64}, L_start)
    W = convert(LinearSubspace{ComplexF64}, L_target)
    if isempty(chart)
        builder = ExtrinsicSubspaceBuilder(
            G, V, W, gamma, tracker_options, endgame_options,
        )
        worker = builder()
        check_subspace_square(worker.homotopy, "extrinsic")
        return WorkerSolveCache(
            exec, builder, worker, starts, algorithm_seed(alg), algorithm_show_progress(alg),
            early_stop_callback(alg),
        )
    end
    chart_builder = ChartExtrinsicSubspaceBuilder(
        G, V, W, chart, gamma, tracker_options, endgame_options,
    )
    chart_worker = chart_builder()
    check_subspace_square(chart_worker.homotopy, "extrinsic")
    return WorkerSolveCache(
        exec, chart_builder, chart_worker, starts, algorithm_seed(alg), algorithm_show_progress(alg),
        early_stop_callback(alg),
    )
end

# Fix parameters, materialize the start points, and place them on `chart` when
# the problem is projective (the chart row is part of the tracked system, so a
# projective representative off the chart is not a solution of it).
function subspace_solve_setup(
        F::System, starts::StartsLike, L_start::LinearSubspace, L_target::LinearSubspace,
        seed::UInt32,
    )
    check_parameter_free(F, "`solve(F, starts, L_start, L_target)`")
    G = F
    check_subspace_pair(G, L_start, L_target)
    rng = Random.MersenneTwister(seed)
    gamma = random_gamma(rng)
    points = start_points(starts)
    projective = is_linear(L_start) && is_linear(L_target) && is_homogeneous(G)
    chart = projective ? randn(rng, ComplexF64, nvariables(G)) : ComplexF64[]
    if projective
        for x in points
            on_chart!(x, chart)
        end
    end
    return G, points, chart, gamma
end

# Three routes, chosen from the coordinates and whether the problem is projective:
# intrinsic, extrinsic, extrinsic on an affine chart.
function CommonSolve.init(
        F::CloneableSystem, starts::StartsLike, L_start::LinearSubspace,
        L_target::LinearSubspace, alg::Continuation = Continuation(),
        exec::E = Threaded(),
    )::WorkerSolveCache{E} where {E <: AbstractExecutor}
    seed = algorithm_seed(alg)
    intrinsic = use_intrinsic(alg.coords, L_start)
    G, points, chart, gamma = subspace_solve_setup(
        as_system(F), starts, L_start, L_target, seed,
    )
    return if intrinsic
        init_intrinsic_subspace(G, points, L_start, L_target, chart, gamma, exec, alg)
    else
        init_extrinsic_subspace(G, points, L_start, L_target, chart, gamma, exec, alg)
    end
end

"""
    solve(F::System, starts, L_start::LinearSubspace, L_target::LinearSubspace,
          alg = Continuation(), exec = Threaded())

Track the solutions `starts` of `V(F) ∩ L_start` to `V(F) ∩ L_target`. The start
points and the returned solutions are ambient, i.e. in the coordinates of `F`.

The algorithm's `coords` option chooses the tracking coordinates:
`SubspaceCoords.INTRINSIC` tracks inside the subspace (`F(A(t)v + a(t))`),
`SubspaceCoords.EXTRINSIC` in ambient space (`[F(x); A(t)x - a(t)]`). The default
`SubspaceCoords.AUTO` picks intrinsic when `dim(L_start) <= codim(L_start)`.

`F` must be parameter-free; fix the values first with [`fix_parameters`](@ref).

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
L₁ = rand_subspace(2; codim = 1)
L₂ = rand_subspace(2; codim = 1)
S₁ = solutions(solve(F, L₁))
result = solve(F, S₁, L₁, L₂)
```
"""
function solve(
        F::CloneableSystem, starts::StartsLike, L_start::LinearSubspace,
        L_target::LinearSubspace, alg::Continuation = Continuation(),
        exec::E = Threaded(),
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(
        CommonSolve.init(F, starts, L_start, L_target, alg, exec),
    )
end

for f in (:(solve), :(CommonSolve.init))
    @eval begin
        $f(
            F::CloneableSystem, starts::StartsLike, L_start::LinearSubspace,
            L_target::LinearSubspace, exec::E,
        ) where {E <: AbstractExecutor} =
            $f(F, starts, L_start, L_target, Continuation(), exec)

        $f(
            ::CloneableSystem, starts, ::LinearSubspace, ::LinearSubspace,
            ::Continuation = Continuation(), ::AbstractExecutor = Threaded(),
        ) = bad_starts(starts)
        $f(
            ::CloneableSystem, starts, ::LinearSubspace, ::LinearSubspace,
            ::AbstractExecutor,
        ) = bad_starts(starts)
    end
end
