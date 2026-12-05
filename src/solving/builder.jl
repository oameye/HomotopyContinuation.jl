## Builder structs: concrete callable types that produce fresh WorkerState from immutable data.

"""
    AbstractPathBuilder

Supertype of the callable builders a solve cache holds. Calling one returns a
worker state for one task, built from immutable data the builder stores.

Every subtype must return worker states sharing nothing mutable, so that any number
of them can track concurrently.
"""
abstract type AbstractPathBuilder end

"""
    ParameterRetargetBuilder

Builder for a parameter homotopy whose target is retargeted between solves.
Unlike a [`ParameterRoute`](@ref) it returns an [`AmbientWorkerState`](@ref), so
the caller keeps the concrete `ParameterHomotopy` handle.
"""
struct ParameterRetargetBuilder <: AbstractPathBuilder
    param_system::System
    start_parameters::Vector{ComplexF64}
    target_parameters::Vector{ComplexF64}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function (b::ParameterRetargetBuilder)()::AmbientWorkerState{ParameterHomotopy}
    sys_eval = clone_system_evaluator(b.param_system)
    H = ParameterHomotopy(sys_eval, b.start_parameters, b.target_parameters)
    eg = endgame_tracker(H, b.tracker_options, b.endgame_options)
    return AmbientWorkerState(H, eg)
end

"""
    ExtrinsicSubspaceBuilder

Builder for moving ambient points from one linear subspace to another via
`ExtrinsicSubspaceHomotopy`. `gamma` is shared across workers so every path
traces the same perturbed homotopy.
"""
struct ExtrinsicSubspaceBuilder <: AbstractPathBuilder
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    gamma::ComplexF64
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function (b::ExtrinsicSubspaceBuilder)()::AmbientWorkerState{ExtrinsicSubspaceHomotopy}
    ev = clone_system_evaluator(b.system)
    H = ExtrinsicSubspaceHomotopy(ev, b.start, b.target; gamma = b.gamma)
    eg = endgame_tracker(H, b.tracker_options, b.endgame_options)
    return AmbientWorkerState(H, eg)
end

"""
    ChartExtrinsicSubspaceBuilder

`ExtrinsicSubspaceBuilder` for a projective problem: the ambient system is
positive-dimensional, so the homotopy is wrapped in an `AffineChartHomotopy`.
A separate type keeps the produced worker-state type concrete.
"""
struct ChartExtrinsicSubspaceBuilder <: AbstractPathBuilder
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function (b::ChartExtrinsicSubspaceBuilder)()::AmbientWorkerState{
        AffineChartHomotopy{ExtrinsicSubspaceHomotopy},
    }
    ev = clone_system_evaluator(b.system)
    H = AffineChartHomotopy(
        ExtrinsicSubspaceHomotopy(ev, b.start, b.target; gamma = b.gamma), b.chart,
    )
    eg = endgame_tracker(H, b.tracker_options, b.endgame_options)
    return AmbientWorkerState(H, eg)
end

"""
    IntrinsicSubspaceBuilder

Builder for tracking inside a linear subspace via `IntrinsicSubspaceHomotopy`.
For a projective problem `chart` is nonempty and the chart row is appended to
the *system*, which leaves the homotopy type unchanged.
"""
struct IntrinsicSubspaceBuilder <: AbstractPathBuilder
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function (b::IntrinsicSubspaceBuilder)()::IntrinsicWorkerState
    ev = clone_system_evaluator(b.system)
    inner = isempty(b.chart) ? ev : SystemEvaluator(AffineChartSystem(ev, b.chart))
    H = IntrinsicSubspaceHomotopy(inner, b.start, b.target; gamma = b.gamma)
    eg = endgame_tracker(H, b.tracker_options, b.endgame_options)
    return IntrinsicWorkerState(
        H, eg, FSVec{ComplexF64}(zeros(ComplexF64, size(H)[2])),
    )
end

"""
    PolyhedralBuilder

Builder for two-phase polyhedral homotopy. Returns `PolyhedralWorkerState` with
coupled toric homotopy + tracker.

The coefficient vectors are shared read-only across workers. Thread safety relies on
`ToricHomotopy` and `CoefficientHomotopy` constructors copying into independent buffers.
"""
struct PolyhedralBuilder{S} <: AbstractPathBuilder
    support_system::S
    start_coeffs::Vector{Vector{ComplexF64}}
    flat_start::Vector{ComplexF64}
    flat_target::Vector{ComplexF64}
    toric_options::TrackerOptions
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function (b::PolyhedralBuilder)()::PolyhedralWorkerState
    # Phase 1: toric — homotopy and tracker are coupled
    toric_eval = clone_system_evaluator(b.support_system)
    toric_H = ToricHomotopy(toric_eval, b.start_coeffs)
    toric_tracker = Tracker(HomotopyEvaluator(toric_H); options = b.toric_options)

    # Phase 2: coefficient
    coeff_eval = clone_system_evaluator(b.support_system)
    coeff_H = CoefficientHomotopy(coeff_eval, b.flat_start, b.flat_target)
    coeff_tracker = endgame_tracker(coeff_H, b.tracker_options, b.endgame_options)

    n = size(toric_eval)[2]
    return PolyhedralWorkerState(
        toric_H, toric_tracker, coeff_tracker, Vector{ComplexF64}(undef, n),
    )
end

## ── Type-erased worker ───────────────────────────────────────────────────────

const WorkerTrackFW = FunctionWrapper{PathResult, Tuple{Vector{ComplexF64}, Int}}
const WorkerBox = Base.RefValue{Any}

struct WorkerTracker{W}
    worker::W
end

(t::WorkerTracker)(x₀::Vector{ComplexF64}, k::Int)::PathResult =
    track_path!(t.worker, x₀, k)

"""
    PathWorker

Concrete, monomorphic handle around a worker state, so that a cache can hold one
without naming which. A subspace route builds an `IntrinsicWorkerState` in
intrinsic coordinates and an `AmbientWorkerState` in ambient ones.
"""
struct PathWorker
    _track!::WorkerTrackFW
    _inner::WorkerBox
end

PathWorker(worker)::PathWorker =
    PathWorker(WorkerTrackFW(WorkerTracker(worker)), WorkerBox(worker))

track_path!(ws::PathWorker, x₀::Vector{ComplexF64}, k::Int)::PathResult =
    ws._track!(x₀, k)

# A copied `FunctionWrapper` keeps a raw pointer to the original closure, so a
# copied worker would track through the original tracker while retargeting the
# copy. Rebuild the wrapper around the copied worker instead.
Base.deepcopy_internal(ws::PathWorker, stackdict::IdDict)::PathWorker = get!(
    () -> PathWorker(Base.deepcopy_internal(ws._inner[], stackdict)),
    stackdict, ws,
)

const BuilderBox = Base.RefValue{Any}

"""
    WorkerPathBuilder

Concrete, monomorphic wrapper around a subspace builder whose workers are
wrapped in [`PathWorker`](@ref)s, so that a cache can hold a builder without
naming which one. Calling it costs one dynamic call per worker.
"""
struct WorkerPathBuilder <: AbstractPathBuilder
    _inner::BuilderBox
end

WorkerPathBuilder(b::AbstractPathBuilder)::WorkerPathBuilder =
    WorkerPathBuilder(BuilderBox(b))

(b::WorkerPathBuilder)()::PathWorker = PathWorker((b._inner[])())
