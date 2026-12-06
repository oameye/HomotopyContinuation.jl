# A route is immutable data; `path_worker` turns it into fresh buffers.
abstract type PathRoute end

abstract type HomotopyRoute <: PathRoute end

# Whether two workers of a route share nothing mutable, which is what lets the
# same paths be tracked on several tasks at once.
builds_independent_workers(::PathRoute)::Bool = true

# Immutable and shared by every task and process. A `DistributedExecutor` ships it
# once per process: `System` and `SystemEvaluator` ship only the lowered spec,
# `ClonedHomotopyRoute` ships the homotopy through the generic serializer, and
# `BuiltHomotopyRoute` ships its build function, so a function defined outside
# `Main` must be loaded on every worker process.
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

path_worker(plan::TrackingPlan{<:HomotopyRoute})::EndgameTracker =
    route_tracker(plan.route, plan.tracker_options, plan.endgame_options)

route_tracker(r::HomotopyRoute, topts::TrackerOptions, eopts::EndgameOptions)::EndgameTracker =
    endgame_tracker(route_homotopy(r), topts, eopts)

worker_pool(::HomotopyRoute)::WorkerPool{EndgameTracker} = WorkerPool{EndgameTracker}()

(plan::TrackingPlan{<:PathRoute, Vector{ComplexF64}})(worker, i::Int)::PathResult =
    track_path!(worker, plan.starts[i], i)

struct SolveCache{E <: AbstractExecutor, P <: TrackingPlan, S}
    executor::E
    plan::P
    workers::WorkerPool{S}
    show_progress::Bool
    early_stop::EarlyStop
end

SolveCache(
    exec::E, plan::TrackingPlan{R}, alg::AbstractAlgorithm,
    workers::WorkerPool = worker_pool(plan.route),
) where {E <: AbstractExecutor, R <: PathRoute} = SolveCache(
    exec, plan, workers, algorithm_show_progress(alg), early_stop_callback(alg),
)

# `start` and `target` are prototypes: every worker tracks on its own clone, and
# the prototypes are never evaluated.
struct TotalDegreeRoute <: HomotopyRoute
    start::SystemEvaluator
    target::SystemEvaluator
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    subspace::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    γ::ComplexF64
end

TotalDegreeRoute(
    start::SystemEvaluator, target::CloneableSystem, γ::ComplexF64;
    A::FSMat{ComplexF64} = FSMat{ComplexF64}(zeros(ComplexF64, 0, 0)),
    perm::Vector{Int} = Int[],
    subspace::LinearSubspace{ComplexF64} = full_subspace(nvariables(target)),
    chart::Vector{ComplexF64} = ComplexF64[],
)::TotalDegreeRoute = TotalDegreeRoute(
    start, clone_system_evaluator(target), A, perm, subspace, chart, γ,
)

function route_homotopy(r::TotalDegreeRoute)::StraightLineHomotopy
    ev = clone_system_evaluator(r.target)
    sliced = codim(r.subspace) > 0 || !isempty(r.chart)
    sliced_ev = sliced ? sliced_evaluator(ev, r.subspace, r.chart) : ev
    target = isempty(r.perm) ? sliced_ev : randomized_evaluator(sliced_ev, r.A, r.perm)
    return StraightLineHomotopy(clone_system_evaluator(r.start), target; γ = r.γ)
end

struct StartTargetRoute{G <: CloneableSystem, S <: CloneableSystem} <: HomotopyRoute
    start::G
    target::S
    chart::Vector{ComplexF64}
    γ::ComplexF64
end

# The chart decides the homotopy type, so the tracker is built on either side of it.
function route_tracker(
        r::StartTargetRoute, topts::TrackerOptions, eopts::EndgameOptions,
    )::EndgameTracker
    H = StraightLineHomotopy(
        clone_system_evaluator(r.start), clone_system_evaluator(r.target); γ = r.γ,
    )
    isempty(r.chart) && return endgame_tracker(H, topts, eopts)
    return endgame_tracker(AffineChartHomotopy(H, r.chart), topts, eopts)
end

# `ParameterHomotopy`, since the tangent shortcut of `CoefficientHomotopy` is valid
# only for systems linear and homogeneous in the parameters.
struct ParameterRoute{S <: SystemLike} <: HomotopyRoute
    system::S
    start_parameters::Vector{ComplexF64}
    target_parameters::Vector{ComplexF64}
end

route_homotopy(r::ParameterRoute)::ParameterHomotopy = ParameterHomotopy(
    clone_system_evaluator(r.system), r.start_parameters, r.target_parameters,
)

# The three routes around a caller's homotopy stay separate types: each gives its
# workers something different (the caller's object, a clone, a fresh build), and
# only the shared one cannot run on several tasks.

struct SharedHomotopyRoute{H <: AbstractHomotopy} <: HomotopyRoute
    homotopy::H
end

route_homotopy(r::SharedHomotopyRoute) = r.homotopy

# Two workers of this route hold one evaluator's tapes.
builds_independent_workers(::SharedHomotopyRoute)::Bool = false

# Rebuilt per task, so the caller's own homotopy is never tracked.
struct ClonedHomotopyRoute{H <: AbstractHomotopy} <: HomotopyRoute
    homotopy::H
end

route_homotopy(r::ClonedHomotopyRoute) = clone_homotopy(r.homotopy)

# `build()` runs per task and must return a fresh homotopy.
struct BuiltHomotopyRoute{F <: Function} <: HomotopyRoute
    build::F
end

route_homotopy(r::BuiltHomotopyRoute) = r.build()
