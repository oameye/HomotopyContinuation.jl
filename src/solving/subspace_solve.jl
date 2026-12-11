struct SubspaceRoute <: PathRoute
    system::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
    coords::SubspaceCoords.T
end

worker_pool(::SubspaceRoute)::WorkerPool{SubspaceTracker} =
    WorkerPool{SubspaceTracker}()

path_worker(plan::TrackingPlan{SubspaceRoute})::SubspaceTracker =
    subspace_worker(plan.route, plan.tracker_options, plan.endgame_options)

subspace_worker(
    r::SubspaceRoute, tracker_options::TrackerOptions, endgame_options::EndgameOptions,
)::SubspaceTracker = SubspaceTracker(
    r.system, r.start, r.target;
    chart = r.chart, gamma = r.gamma, coords = r.coords, tracker_options, endgame_options,
)

function SubspaceTracker(
        F::System, start::LinearSubspace, target::LinearSubspace;
        chart::AbstractVector{<:Number} = ComplexF64[], gamma::Number = DEFAULT_GAMMA,
        coords::SubspaceCoords.T = SubspaceCoords.INTRINSIC,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )::SubspaceTracker
    check_subspace_pair(F, start, target)
    chart = Vector{ComplexF64}(chart)
    isempty(chart) || length(chart) == nvariables(F) || throw(
        ArgumentError("The chart has length $(length(chart)), expected $(nvariables(F))."),
    )
    ev = clone_system_evaluator(F)
    charted = isempty(chart) ? ev : SystemEvaluator(AffineChartSystem(ev, chart))
    intrinsic_ev = coords == SubspaceCoords.INTRINSIC ? charted : ev
    intrinsic = IntrinsicSubspaceHomotopy(intrinsic_ev, start, target; gamma)
    extrinsic = ExtrinsicSubspaceHomotopy(ev, start, target; gamma)
    eg = if coords == SubspaceCoords.INTRINSIC
        endgame_tracker(intrinsic, tracker_options, endgame_options)
    elseif isempty(chart)
        endgame_tracker(extrinsic, tracker_options, endgame_options)
    else
        endgame_tracker(
            AffineChartHomotopy(extrinsic, chart), tracker_options, endgame_options,
        )
    end
    u = FSVec{ComplexF64}(zeros(ComplexF64, size(intrinsic)[2]))
    return SubspaceTracker(coords, intrinsic, extrinsic, eg, u)
end

track(
    T::SubspaceTracker, x₀::AbstractVector{<:Number}; path_number::Integer = 0,
)::PathResult = track_path!(T, convert(Vector{ComplexF64}, x₀), Int(path_number))

function set_subspaces!(
        T::SubspaceTracker, start::LinearSubspace, target::LinearSubspace,
    )::Nothing
    if T.coords == SubspaceCoords.INTRINSIC
        set_subspaces!(T.intrinsic, start, target)
    else
        set_subspaces!(T.extrinsic, start, target)
    end
    return nothing
end

# Copied: the caller's `starts` outlives the result and a sweep reuses it per target.
function track_path!(
        ws::AmbientWorkerState, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    track!(ws.tracker, x₀)
    return PathResult(ws.tracker; path_number = k, start_solution = copy(x₀))
end

function track_path!(
        ws::SubspaceTracker, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    if ws.coords == SubspaceCoords.EXTRINSIC
        track!(ws.tracker, x₀)
        return PathResult(ws.tracker; path_number = k, start_solution = copy(x₀))
    end
    intrinsic_coordinates!(ws.u, ws.intrinsic, x₀, complex(1.0))
    track!(ws.tracker, ws.u)
    pr = PathResult(ws.tracker; path_number = k, start_solution = copy(x₀))
    return to_ambient(pr, ws.intrinsic)
end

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

function check_subspace_square(ws::SubspaceTracker)::Nothing
    m, n = size(ws.tracker.tracker.homotopy)
    regime = ws.coords == SubspaceCoords.INTRINSIC ? "intrinsic" : "extrinsic"
    m == n || throw(
        ArgumentError(
            "The $regime subspace homotopy has $m equation(s) in $n unknown(s). " *
                "Tracking between subspaces requires a square homotopy; check the " *
                "dimension of the subspaces against the number of equations.",
        ),
    )
    return nothing
end

# The first worker is built here, because the square check reads its homotopy.
function init_subspace(
        G::System, starts::Vector{Vector{ComplexF64}},
        L_start::LinearSubspace, L_target::LinearSubspace,
        chart::Vector{ComplexF64}, gamma::ComplexF64,
        exec::E, alg::AbstractAlgorithm,
    )::SolveCache{E} where {E <: AbstractExecutor}
    coords = use_intrinsic(alg.coords, L_start) ? SubspaceCoords.INTRINSIC :
        SubspaceCoords.EXTRINSIC
    route = SubspaceRoute(
        G, convert(LinearSubspace{ComplexF64}, L_start),
        convert(LinearSubspace{ComplexF64}, L_target), chart, gamma, coords,
    )
    plan = TrackingPlan(route, starts, alg)
    worker = path_worker(plan)
    check_subspace_square(worker)
    return SolveCache(exec, plan, alg, WorkerPool([worker]))
end

# The chart row is part of the tracked system, so a projective representative
# off the chart is not a solution of it.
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

function CommonSolve.init(
        F::CloneableSystem, starts::StartsLike, L_start::LinearSubspace,
        L_target::LinearSubspace, alg::Continuation = Continuation(),
        exec::E = Threaded(),
    )::SolveCache{E} where {E <: AbstractExecutor}
    G, points, chart, gamma = subspace_solve_setup(
        as_system(F), starts, L_start, L_target, algorithm_seed(alg),
    )
    return init_subspace(G, points, L_start, L_target, chart, gamma, exec, alg)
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
