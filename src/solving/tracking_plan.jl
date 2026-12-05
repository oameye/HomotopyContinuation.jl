## The setup product of a solve: how its paths are tracked, as immutable data that
## every task and process shares, and the cache that pairs it with an executor.

"""
    PathRoute

Supertype of the package-owned descriptions of how one solve builds its homotopy.
A route is immutable data; [`path_worker`](@ref) turns it into fresh buffers.
"""
abstract type PathRoute end

"""
    HomotopyRoute

A [`PathRoute`](@ref) whose worker is the endgame tracker of one homotopy, built
by `route_homotopy(route)`.
"""
abstract type HomotopyRoute <: PathRoute end

# Whether two workers of a route share nothing mutable, which is what lets the
# same paths be tracked on several tasks at once.
builds_independent_workers(::PathRoute)::Bool = true

"""
    TrackingPlan{R <: PathRoute, X}

How the paths of one solve are tracked: the route, the start solutions (each of
type `X`, which is a point unless the route pairs it with more), the
tracker and endgame options, the checkers that re-test squared-up endpoints, and
the seed every random draw descends from. Immutable and shared by every task and
process; [`path_worker`](@ref) builds the buffers one task tracks with.
"""
struct TrackingPlan{R <: PathRoute, X} <: PathWork{PathResult}
    route::R
    starts::Vector{X}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    # One checker when the system was squared up, none when it was already square.
    excess_checkers::ExcessCheckers
    seed::UInt32
end

TrackingPlan(
    route::PathRoute, starts::Vector, alg::AbstractAlgorithm,
    excess_checkers::ExcessCheckers = ExcessCheckers(),
) = TrackingPlan(
    route, starts, algorithm_tracker_options(alg), algorithm_endgame_options(alg),
    excess_checkers, algorithm_seed(alg),
)

builds_independent_workers(plan::TrackingPlan)::Bool =
    builds_independent_workers(plan.route)

path_worker(plan::TrackingPlan{<:HomotopyRoute})::EndgameTracker = endgame_tracker(
    route_homotopy(plan.route), plan.tracker_options, plan.endgame_options,
)

worker_type(::Type{<:HomotopyRoute}) = EndgameTracker

(plan::TrackingPlan{<:PathRoute, Vector{ComplexF64}})(worker, i::Int)::PathResult =
    track_path!(worker, plan.starts[i], i)

"""
    SolveCache{E, P, S}

What `CommonSolve.init` returns for a solve that tracks a fixed list of start
solutions: the [`TrackingPlan`](@ref), the executor `E` that runs it, and the
worker states of this process, built when a run first needs them.
"""
struct SolveCache{E <: AbstractExecutor, P <: TrackingPlan, S}
    executor::E
    plan::P
    workers::WorkerPool{S}
    show_progress::Bool
    early_stop::EarlyStop
end

SolveCache(
    exec::E, plan::TrackingPlan{R}, alg::AbstractAlgorithm,
    workers::WorkerPool = WorkerPool{worker_type(R)}(),
) where {E <: AbstractExecutor, R <: PathRoute} = SolveCache(
    exec, plan, workers, algorithm_show_progress(alg), early_stop_callback(alg),
)

# ── Routes whose worker is one endgame tracker ──────────────────────────────

# The target of a straight-line homotopy: a clone of `target`, sliced by
# `subspace` and `chart` when either adds a row, then squared up by `A` and
# `perm` when `perm` is nonempty.
function prepared_target(
        target::CloneableSystem, A::FSMat{ComplexF64}, perm::Vector{Int},
        subspace::LinearSubspace{ComplexF64}, chart::Vector{ComplexF64},
    )::SystemEvaluator
    ev = clone_system_evaluator(target)
    sliced = codim(subspace) > 0 || !isempty(chart)
    sliced_ev = sliced ? sliced_evaluator(ev, subspace, chart) : ev
    return isempty(perm) ? sliced_ev : randomized_evaluator(sliced_ev, A, perm)
end

"""
    TotalDegreeRoute{S}

The total-degree homotopy towards `target`, prepared as `prepared_target`
describes. `degrees` are those of the square system tracked.
"""
struct TotalDegreeRoute{S <: CloneableSystem} <: HomotopyRoute
    degrees::Vector{Int}
    target::S
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    subspace::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    γ::ComplexF64
end

TotalDegreeRoute(
    degrees::Vector{Int}, target::S, γ::ComplexF64;
    A::FSMat{ComplexF64} = FSMat{ComplexF64}(zeros(ComplexF64, 0, 0)),
    perm::Vector{Int} = Int[],
    subspace::LinearSubspace{ComplexF64} = full_subspace(nvariables(target)),
    chart::Vector{ComplexF64} = ComplexF64[],
) where {S <: CloneableSystem} =
    TotalDegreeRoute{S}(degrees, target, A, perm, subspace, chart, γ)

route_homotopy(r::TotalDegreeRoute)::StraightLineHomotopy = StraightLineHomotopy(
    total_degree_startevaluator(r.degrees),
    prepared_target(r.target, r.A, r.perm, r.subspace, r.chart);
    γ = r.γ,
)

"""
    MultiHomogeneousRoute

The multi-homogeneous total-degree homotopy. The start system is a `System`
like the target. `subspace` holds the chart rows, one per variable group, and is
codimension zero when the system is not homogeneous.
"""
struct MultiHomogeneousRoute <: HomotopyRoute
    start::System
    target::System
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    subspace::LinearSubspace{ComplexF64}
    γ::ComplexF64
end

route_homotopy(r::MultiHomogeneousRoute)::StraightLineHomotopy = StraightLineHomotopy(
    clone_system_evaluator(r.start),
    prepared_target(r.target, r.A, r.perm, r.subspace, ComplexF64[]);
    γ = r.γ,
)

"""
    StartTargetRoute{G, S}

The straight-line homotopy between two parameter-free systems. `chart` is empty
unless they are homogeneous, and goes on the homotopy.
"""
struct StartTargetRoute{G <: CloneableSystem, S <: CloneableSystem} <: HomotopyRoute
    start::G
    target::S
    chart::Vector{ComplexF64}
    γ::ComplexF64
end

function route_homotopy(r::StartTargetRoute)
    H = StraightLineHomotopy(
        clone_system_evaluator(r.start), clone_system_evaluator(r.target); γ = r.γ,
    )
    return isempty(r.chart) ? H : AffineChartHomotopy(H, r.chart)
end

"""
    ParameterRoute{S}

The parameter homotopy of `system` from `start_parameters` to
`target_parameters`, through `ParameterHomotopy` (general parameter dependence;
`CoefficientHomotopy`'s tangent shortcut is only valid for systems linear and
homogeneous in the parameters).
"""
struct ParameterRoute{S <: SystemLike} <: HomotopyRoute
    system::S
    start_parameters::Vector{ComplexF64}
    target_parameters::Vector{ComplexF64}
end

route_homotopy(r::ParameterRoute)::ParameterHomotopy = ParameterHomotopy(
    clone_system_evaluator(r.system), r.start_parameters, r.target_parameters,
)

"""
    SharedHomotopyRoute{H}

A caller's homotopy tracked as it stands, so a cache holding one runs on one
task. [`ClonedHomotopyRoute`](@ref) is what the other executors get.
"""
struct SharedHomotopyRoute{H <: AbstractHomotopy} <: HomotopyRoute
    homotopy::H
end

route_homotopy(r::SharedHomotopyRoute) = r.homotopy

# Two workers of this route hold one evaluator's tapes.
builds_independent_workers(::SharedHomotopyRoute)::Bool = false

"""
    ClonedHomotopyRoute{H}

A caller's homotopy rebuilt per task, so the caller's own is never tracked.
"""
struct ClonedHomotopyRoute{H <: AbstractHomotopy} <: HomotopyRoute
    homotopy::H
end

route_homotopy(r::ClonedHomotopyRoute) = clone_homotopy(r.homotopy)

"""
    BuiltHomotopyRoute{F}

A homotopy built by calling `build()` per task, which must return a fresh one.
"""
struct BuiltHomotopyRoute{F <: Function} <: HomotopyRoute
    build::F
end

route_homotopy(r::BuiltHomotopyRoute) = r.build()
