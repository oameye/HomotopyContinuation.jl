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

"""
    ExtrinsicSubspaceRoute

Moving ambient points from one linear subspace to another via
`ExtrinsicSubspaceHomotopy`. `gamma` is shared across workers so every path
traces the same perturbed homotopy. The worker keeps the homotopy beside the
tracker, so a sweep can retarget it.
"""
struct ExtrinsicSubspaceRoute <: PathRoute
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    gamma::ComplexF64
end

worker_type(::Type{ExtrinsicSubspaceRoute}) = AmbientWorkerState{ExtrinsicSubspaceHomotopy}

function path_worker(
        plan::TrackingPlan{ExtrinsicSubspaceRoute},
    )::AmbientWorkerState{ExtrinsicSubspaceHomotopy}
    r = plan.route
    H = ExtrinsicSubspaceHomotopy(
        clone_system_evaluator(r.system), r.start, r.target; gamma = r.gamma,
    )
    return AmbientWorkerState(
        H, endgame_tracker(H, plan.tracker_options, plan.endgame_options),
    )
end

"""
    ChartExtrinsicSubspaceRoute

[`ExtrinsicSubspaceRoute`](@ref) for a projective problem: the ambient system is
positive-dimensional, so the homotopy is wrapped in an `AffineChartHomotopy`. A
separate type keeps the worker-state type concrete.
"""
struct ChartExtrinsicSubspaceRoute <: PathRoute
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
end

worker_type(::Type{ChartExtrinsicSubspaceRoute}) =
    AmbientWorkerState{AffineChartHomotopy{ExtrinsicSubspaceHomotopy}}

function path_worker(
        plan::TrackingPlan{ChartExtrinsicSubspaceRoute},
    )::AmbientWorkerState{AffineChartHomotopy{ExtrinsicSubspaceHomotopy}}
    r = plan.route
    H = AffineChartHomotopy(
        ExtrinsicSubspaceHomotopy(
            clone_system_evaluator(r.system), r.start, r.target; gamma = r.gamma,
        ),
        r.chart,
    )
    return AmbientWorkerState(
        H, endgame_tracker(H, plan.tracker_options, plan.endgame_options),
    )
end

"""
    IntrinsicSubspaceRoute

Tracking inside a linear subspace via `IntrinsicSubspaceHomotopy`. For a
projective problem `chart` is nonempty and the chart row is appended to the
*system*, which leaves the homotopy type unchanged.
"""
struct IntrinsicSubspaceRoute <: PathRoute
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
end

worker_type(::Type{IntrinsicSubspaceRoute}) = IntrinsicWorkerState

function path_worker(plan::TrackingPlan{IntrinsicSubspaceRoute})::IntrinsicWorkerState
    r = plan.route
    ev = clone_system_evaluator(r.system)
    inner = isempty(r.chart) ? ev : SystemEvaluator(AffineChartSystem(ev, r.chart))
    H = IntrinsicSubspaceHomotopy(inner, r.start, r.target; gamma = r.gamma)
    eg = endgame_tracker(H, plan.tracker_options, plan.endgame_options)
    return IntrinsicWorkerState(H, eg, FSVec{ComplexF64}(zeros(ComplexF64, size(H)[2])))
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

# The first worker is built here: the homotopy it holds is what the square check
# reads, and it serves the first task of the first run.
function subspace_cache(
        exec::E, plan::TrackingPlan, alg::AbstractAlgorithm, regime::String,
    )::SolveCache{E} where {E <: AbstractExecutor}
    worker = path_worker(plan)
    check_subspace_square(worker.homotopy, regime)
    return SolveCache(exec, plan, alg, WorkerPool([worker]))
end

function init_intrinsic_subspace(
        G::System, starts::Vector{Vector{ComplexF64}},
        L_start::LinearSubspace, L_target::LinearSubspace,
        chart::Vector{ComplexF64}, gamma::ComplexF64,
        exec::E, alg::AbstractAlgorithm,
    )::SolveCache{E} where {E <: AbstractExecutor}
    route = IntrinsicSubspaceRoute(
        G, convert(LinearSubspace{ComplexF64}, L_start),
        convert(LinearSubspace{ComplexF64}, L_target), chart, gamma,
    )
    return subspace_cache(exec, TrackingPlan(route, starts, alg), alg, "intrinsic")
end

# An empty chart means the affine route; a chart wraps the homotopy. The two
# routes are different concrete types.
function init_extrinsic_subspace(
        G::System, starts::Vector{Vector{ComplexF64}},
        L_start::LinearSubspace, L_target::LinearSubspace,
        chart::Vector{ComplexF64}, gamma::ComplexF64,
        exec::E, alg::AbstractAlgorithm,
    )::SolveCache{E} where {E <: AbstractExecutor}
    V = convert(LinearSubspace{ComplexF64}, L_start)
    W = convert(LinearSubspace{ComplexF64}, L_target)
    isempty(chart) && return subspace_cache(
        exec, TrackingPlan(ExtrinsicSubspaceRoute(G, V, W, gamma), starts, alg), alg,
        "extrinsic",
    )
    route = ChartExtrinsicSubspaceRoute(G, V, W, chart, gamma)
    return subspace_cache(exec, TrackingPlan(route, starts, alg), alg, "extrinsic")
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
    )::SolveCache{E} where {E <: AbstractExecutor}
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
