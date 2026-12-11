"""
    Irreducibility

Whether a [`WitnessSet`](@ref) has been shown to be irreducible:
`Irreducibility.IRREDUCIBLE`, or `Irreducibility.UNKNOWN` before
[`Decomposition`](@ref) has decided.
"""
@enumx Irreducibility::Int8 begin
    UNKNOWN
    IRREDUCIBLE
end

@enumx Geometry::Int8 begin
    AFFINE
    PROJECTIVE
end

witness_geometry(F::System, L::LinearSubspace)::Geometry.T =
    is_linear(L) && is_homogeneous(F) ? Geometry.PROJECTIVE : Geometry.AFFINE

"""
    WitnessSetCode.SUCCESS
    WitnessSetCode.MONODROMY_STOPPED
    WitnessSetCode.PATHS_LOST
    WitnessSetCode.UNDECIDED_QUERIES

What the computation of a [`WitnessSet`](@ref) knows it may have missed, read with
[`return_code`](@ref). `SUCCESS` when nothing is known to be missing.
`MONODROMY_STOPPED` when the last [`Monodromy`](@ref) run that filled the set
ended short of `MonodromyCode.SUCCESS`. `PATHS_LOST` when [`nlost_paths`](@ref) is
positive. `UNDECIDED_QUERIES` when [`undecided_queries`](@ref) is positive. When
several hold, the first in this list is returned. A witness set other than
`SUCCESS` may miss witness points.
"""
@enumx WitnessSetCode::Int8 begin
    SUCCESS
    MONODROMY_STOPPED
    PATHS_LOST
    UNDECIDED_QUERIES
end

"""
    WitnessSet(F, L, points; undecided = [], undecided_queries = 0, lost_paths = 0,
               monodromy_stopped = false)

Store the points `points` of `V(F) ∩ L` as a witness set. `F` is the system,
`L` the (affine) linear subspace, and `points` the witness points (only the
nonsingular solutions are kept). `undecided` holds points of `V(F) ∩ L` whose
place a membership query could not decide, see [`undecided_points`](@ref); they
are not witness points and do not count towards the degree. `undecided_queries`
counts the points of this slice that a hypersurface query could not place, see
[`undecided_queries`](@ref). `lost_paths` counts the paths towards witness points
that failed, see [`nlost_paths`](@ref), and `monodromy_stopped` records that the
monodromy run that filled the set stopped short of success; both enter its
[`return_code`](@ref).
"""
struct WitnessSet{S <: System} <: AbstractResult
    F::S
    L::LinearSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
    geometry::Geometry.T
    irreducibility::Irreducibility.T
    undecided::Vector{Vector{ComplexF64}}
    undecided_queries::Int
    lost_paths::Int
    monodromy_stopped::Bool
end

function WitnessSet(
        F::System,
        L::LinearSubspace,
        R::Vector{Vector{ComplexF64}};
        geometry::Geometry.T = witness_geometry(F, L),
        irreducibility::Irreducibility.T = Irreducibility.UNKNOWN,
        undecided::Vector{Vector{ComplexF64}} = Vector{ComplexF64}[],
        undecided_queries::Int = 0,
        lost_paths::Int = 0,
        monodromy_stopped::Bool = false,
    )
    nparameters(F) == 0 || throw(
        ArgumentError(
            "a `WitnessSet` requires a parameter-free system, but the system has " *
                "$(nparameters(F)) parameter(s). Fix them first with " *
                "`fix_parameters(F, p)`.",
        ),
    )
    return WitnessSet(
        F, convert(LinearSubspace{ComplexF64}, L), R, geometry, irreducibility,
        undecided, undecided_queries, lost_paths, monodromy_stopped,
    )
end

"""
    system(W::WitnessSet)

Return the system stored in `W`.
"""
system(W::WitnessSet) = W.F

"""
    linear_subspace(W::WitnessSet)

Return the linear subspace stored in `W`.
"""
linear_subspace(W::WitnessSet) = W.L

"""
    solutions(W::WitnessSet)

Return the witness points stored in `W`.
"""
solutions(W::WitnessSet) = W.R

"""
    degree(W::WitnessSet)

Return the degree of the witness set, i.e. the number of witness points.
"""
degree(W::WitnessSet)::Int = length(W.R)

"""
    dim(W::WitnessSet)

The dimension of the algebraic set encoded by the witness set.
"""
dim(W::WitnessSet)::Int = codim(W.L)

dim_greater(a, b)::Bool = dim(a) > dim(b)

"""
    codim(W::WitnessSet)

The codimension of the algebraic set encoded by the witness set.
"""
codim(W::WitnessSet)::Int = dim(W.L)

"""
    irreducibility(W::WitnessSet) -> Irreducibility.T

`Irreducibility.IRREDUCIBLE` if `W` was computed to be irreducible and
`Irreducibility.UNKNOWN` if [`Decomposition`](@ref) has not decided.
"""
irreducibility(W::WitnessSet)::Irreducibility.T = W.irreducibility

"""
    undecided_points(W::WitnessSet)

The points of `V(F) ∩ L` that [`Regeneration`](@ref) or
[`Intersection`](@ref) could not place: the membership query that decides whether
the point is junk failed on every attempt (`MembershipCode.UNDECIDED`). They are
kept here rather than dropped or counted as witness points;
[`Decomposition`](@ref) reports them as an unresolved witness set.
"""
undecided_points(W::WitnessSet)::Vector{Vector{ComplexF64}} = W.undecided

"""
    undecided_queries(W::WitnessSet) -> Int

How many points of this slice [`Regeneration`](@ref) or [`Intersection`](@ref)
could not test against a later hypersurface: the membership query failed on every
attempt (`MembershipCode.UNDECIDED`). Such a point is regenerated into the next
codimension as a point off the hypersurface, so a positive count means `W` may
miss up to that many witness points.
"""
undecided_queries(W::WitnessSet)::Int = W.undecided_queries

"""
    nlost_paths(W::WitnessSet) -> Int

How many paths towards witness points of `W` failed: the u-homotopy paths of
[`Regeneration`](@ref) or [`Intersection`](@ref) that failed before reaching the
endgame, and the points that did not arrive when `W` was moved to a new subspace. A positive count means `W` may miss up to that many witness points.
"""
nlost_paths(W::WitnessSet)::Int = W.lost_paths

"""
    return_code(W::WitnessSet) -> WitnessSetCode.T

The [`WitnessSetCode`](@ref) that says whether the computation of `W` knows it may
have missed witness points, and why.
"""
function return_code(W::WitnessSet)::WitnessSetCode.T
    W.monodromy_stopped && return WitnessSetCode.MONODROMY_STOPPED
    W.lost_paths > 0 && return WitnessSetCode.PATHS_LOST
    W.undecided_queries > 0 && return WitnessSetCode.UNDECIDED_QUERIES
    return WitnessSetCode.SUCCESS
end

function Base.show(io::IO, W::WitnessSet)
    print(io, "Witness set for dimension $(dim(W)) of degree $(degree(W))")
    u = length(W.undecided)
    u > 0 && print(io, " and $u undecided point(s)")
    q = W.undecided_queries
    q > 0 && print(io, ", $q undecided hypersurface quer$(q == 1 ? "y" : "ies")")
    l = W.lost_paths
    l > 0 && print(io, ", $l lost path(s)")
    W.monodromy_stopped && print(io, ", monodromy stopped before its trace test passed")
    return
end

function LA.rank(F::System; rng::Random.AbstractRNG = Random.default_rng())::Int
    m, n = size(F)
    u = FSVec{ComplexF64}(zeros(ComplexF64, m))
    U = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    x = FSVec{ComplexF64}(randn(rng, ComplexF64, n))
    p = FSVec{ComplexF64}(ComplexF64[])
    evaluate_and_jacobian!(u, U, clone_system_evaluator(F), x, p)
    return LA.rank(Matrix(U))
end

# An upper bound on the dimension of `V(F)`.
corank(F::System, rng::Random.AbstractRNG = Random.default_rng())::Int =
    nvariables(F) - LA.rank(F; rng = rng)

const SliceSolver = Union{TotalDegree, Polyhedral}

# The step limits let a move that degenerates fail fast. `Witness()` keeps the default
# limits for its slice solve, because some nonsingular slice points need more steps.
const WITNESS_ENDGAME = EndgameOptions(;
    max_endgame_steps = 100, max_endgame_extended_steps = 100,
)

@enumx DimensionSpec::Int8 begin
    RANK
    DIM
    CODIM
end

"""
    Witness(solver = TotalDegree(); dim, codim, seed, show_progress)

Compute a [`WitnessSet`](@ref) for a system by intersecting it with a random
linear subspace of complementary dimension, or move an existing witness set to a
new subspace.

`solver` is the algorithm of the underlying intersection, [`TotalDegree`](@ref)
or [`Polyhedral`](@ref), and carries the tracker and endgame options of that
intersection and of every move `solve(W, L, alg)` and [`trace_test`](@ref); with a
[`Monodromy`](@ref) solver, which runs no endgame, neither do the moves. With a
[`Monodromy`](@ref) solver the witness points are found by tracking loops of
subspaces from one point of the component, which avoids the paths of a full solve.
This needs `dim` or `codim`, since the rank only bounds the dimension. The loops
stop on a trace test, and a run that ends without passing it warns that the
witness set may be incomplete and returns it with [`return_code`](@ref)
`WitnessSetCode.MONODROMY_STOPPED`; [`trace_test`](@ref) checks a witness set
afterwards.

## Options

* `dim`, `codim`: the dimension (resp. codimension) of the component of interest.
  Give at most one; with neither, the dimension is estimated from the rank of the
  system. Non-negative.
* `seed`: the `UInt32` every random choice descends from, including the seed of
  `solver`. Random by default.
* `show_progress = true`: let `solver` draw its progress bar; `false` silences it.
"""
struct Witness{S <: Union{SliceSolver, Monodromy}} <: AbstractAlgorithm
    seed::UInt32
    show_progress::Bool
    dimension::DimensionSpec.T
    # Unused under `RANK`, where the dimension is read off the system.
    k::Int
    solver::S
end

function show_fields(io::IO, alg::Witness)::Nothing
    show_field(io, :seed, alg.seed)
    show_field(io, :show_progress, alg.show_progress)
    alg.dimension == DimensionSpec.DIM && print(io, "\n • dim → ", alg.k)
    alg.dimension == DimensionSpec.CODIM && print(io, "\n • codim → ", alg.k)
    show_field(io, :solver, alg.solver)
    return nothing
end

function Witness(
        solver::Union{SliceSolver, Monodromy} = TotalDegree();
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
        dimension...,
    )
    spec, k = dimension_spec(values(dimension))
    solver isa Monodromy && spec == DimensionSpec.RANK && throw(
        ArgumentError(
            "`Witness` with a `Monodromy` solver needs the `dim` or `codim` of " *
                "the component of interest.",
        ),
    )
    return Witness(seed, show_progress, spec, k, solver)
end

algorithm_tracker_options(alg::Witness)::TrackerOptions =
    algorithm_tracker_options(alg.solver)
algorithm_endgame_options(alg::Witness)::EndgameOptions =
    algorithm_endgame_options(alg.solver)
algorithm_seed(alg::Witness)::UInt32 = alg.seed
algorithm_show_progress(alg::Witness)::Bool = alg.show_progress

dimension_spec(::@NamedTuple{})::Tuple{DimensionSpec.T, Int} = (DimensionSpec.RANK, 0)
dimension_spec(d::NamedTuple{(:dim,), <:Tuple{Integer}})::Tuple{DimensionSpec.T, Int} =
    (DimensionSpec.DIM, checked_dimension(d.dim, :dim))
dimension_spec(d::NamedTuple{(:codim,), <:Tuple{Integer}})::Tuple{DimensionSpec.T, Int} =
    (DimensionSpec.CODIM, checked_dimension(d.codim, :codim))
function dimension_spec(d::NamedTuple)::Tuple{DimensionSpec.T, Int}
    ks = keys(d)
    issubset(ks, (:dim, :codim)) && length(ks) == 2 && throw(
        ArgumentError("`Witness` takes at most one of `dim` and `codim`."),
    )
    throw(
        ArgumentError(
            "`Witness` got unsupported keyword(s) or values $(d); `dim` and `codim` " *
                "take an integer.",
        ),
    )
end

function checked_dimension(k::Integer, name::Symbol)::Int
    check_option(k >= 0, name, k, "non-negative")
    check_option(k <= typemax(Int), name, k, "at most $(typemax(Int))")
    return Int(k)
end

function witness_solver(alg::Witness, seed::UInt32)
    solver = reseed(alg.solver, seed)
    return algorithm_show_progress(alg) ? solver : without_progress(solver)
end

@noinline solve_witness_cache(cache::SolveCache)::Result = CommonSolve.solve!(cache)

function witness_init(
        F::System,
        L::LinearSubspace,
        rng::Random.MersenneTwister,
        alg::Witness{<:SliceSolver},
        exec::AbstractExecutor,
    )::Vector{Vector{ComplexF64}}
    chart = witness_geometry(F, L) == Geometry.PROJECTIVE ?
        random_affine_chart(rng, F) : ComplexF64[]
    # The inner seed descends from `rng`, so one seed reproduces subspace and solve.
    solver = witness_solver(alg, rand(rng, UInt32))
    res = solve_witness_cache(init_witness_slice(F, L, chart, solver, exec))
    return [solution(pr) for pr in results(res; singularity = Singularity.NONSINGULAR)]
end

init_witness_slice(
    F::System, L::LinearSubspace, chart::Vector{ComplexF64},
    solver::TotalDegree, exec::AbstractExecutor,
) = init_sliced_total_degree(F, L, chart, solver, exec)

# The polyhedral route redraws its own chart, so the chart above is unused there.
init_witness_slice(
    F::System, L::LinearSubspace, ::Vector{ComplexF64},
    solver::Polyhedral, exec::AbstractExecutor,
) = CommonSolve.init(F, L, solver, exec)

# The gamma perturbation only rescales the linear equations by a unit complex, so
# the start points stay exact.
function move_witness_points(
        F::System,
        starts::AbstractVector{<:AbstractVector},
        L_start::LinearSubspace,
        L_target::LinearSubspace,
        rng::Random.MersenneTwister,
        geometry::Geometry.T,
        chart::Vector{ComplexF64},
        alg::Witness,
        exec::AbstractExecutor,
    )::Result
    gamma = random_gamma(rng)
    c = geometry == Geometry.PROJECTIVE ?
        (isempty(chart) ? randn(rng, ComplexF64, nvariables(F)) : chart) :
        ComplexF64[]
    points = Vector{ComplexF64}[ComplexF64.(s) for s in starts]
    if geometry == Geometry.PROJECTIVE
        for x in points
            on_chart!(x, c)
        end
    end
    coords = use_intrinsic(SubspaceCoords.AUTO, L_start) ? SubspaceCoords.INTRINSIC :
        SubspaceCoords.EXTRINSIC
    work = MoveWork(
        F, convert(LinearSubspace{ComplexF64}, L_start),
        convert(LinearSubspace{ComplexF64}, L_target), c, gamma, coords, points,
        algorithm_tracker_options(alg), algorithm_endgame_options(alg),
    )
    prs = map_paths(
        exec, WorkerPool{SubspaceTracker}(), work, 1:length(points), NoReport(),
        NoStop(),
    )
    return Result(prs, length(points), algorithm_seed(alg))
end

struct MoveWork <: PathWork{PathResult}
    F::System
    start::LinearSubspace{ComplexF64}
    target::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
    coords::SubspaceCoords.T
    points::Vector{Vector{ComplexF64}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

path_worker(w::MoveWork)::SubspaceTracker = SubspaceTracker(
    w.F, w.start, w.target;
    w.chart, w.gamma, w.coords, w.tracker_options, w.endgame_options,
)

(w::MoveWork)(T::SubspaceTracker, i::Int)::PathResult =
    track(T, w.points[i]; path_number = i)

# A regular endpoint near a singular one is still a witness point. Two regular paths
# on one point mean a path jumped: one copy is kept and the caller counts the other.
function arrived_points(res::Result)::Vector{Vector{ComplexF64}}
    R = Vector{ComplexF64}[
        solution(pr) for pr in path_results(res) if is_success(pr) && !pr.singular
    ]
    isempty(R) && return R
    return unique_points(R; atol = DEFAULT_CLUSTER_ATOL, rtol = DEFAULT_CLUSTER_RTOL)
end

"""
    solve(F, alg::Witness, exec = Threaded())

Compute a [`WitnessSet`](@ref) for `F` in the dimension (resp. codimension) the
algorithm names, by sampling a random affine linear subspace `L` and solving
`V(F) ∩ L`.

    solve(F, L::LinearSubspace, alg::Witness, exec = Threaded())

Compute a [`WitnessSet`](@ref) for `F` and the given (affine) linear subspace `L`.

    solve(W::WitnessSet, L::LinearSubspace, alg = Witness())

Move the witness set `W` to the new linear subspace `L`. A point whose path
fails, ends singular or ends on the endpoint of another path is lost; the moved
set keeps one copy of a shared endpoint, adds the lost points to its
[`nlost_paths`](@ref) and a warning counts them.
The [`undecided_points`](@ref) move along, and a second warning counts those lost.

`F` may be any system input [`solve`](@ref) takes, and must be parameter-free;
fix the values first with [`fix_parameters`](@ref): the parameters are
substituted into `F` and the returned witness set stores the resulting
parameter-free `System`.

Every random choice descends from the algorithm's `seed`, so passing the same
`seed` reproduces the same witness set regardless of the state of the global
random number generator.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
W = solve(F, Witness())   # Witness set for dimension 1 of degree 2
```
"""
function solve(
        F::CloneableSystem,
        alg::Witness{<:SliceSolver},
        exec::AbstractExecutor = Threaded(),
    )::WitnessSet
    F = as_system(F)
    check_parameter_free(F, "`Witness`")
    rng = Random.MersenneTwister(algorithm_seed(alg))
    n = nvariables(F)
    projective = is_homogeneous(F)
    variety_dim = if alg.dimension == DimensionSpec.RANK
        corank(F, rng) - Int(projective)
    elseif alg.dimension == DimensionSpec.CODIM
        n - alg.k - Int(projective)
    else
        alg.k
    end
    variety_dim < 0 && throw(
        ArgumentError(
            "The variety has negative dimension $variety_dim (V(F) is empty).",
        ),
    )
    L = variety_dim == 0 ? full_subspace(n) :
        rand_subspace(rng, n; codim = variety_dim, linear = projective)
    # `rng` and not a fresh one from `seed`, so the chart drawn downstream is
    # independent of `L`.
    return witness_set(F, L, rng, alg, exec)
end

function solve(
        F::CloneableSystem,
        alg::Witness{<:Monodromy},
        exec::AbstractExecutor = Threaded(),
    )::WitnessSet
    rng = Random.MersenneTwister(algorithm_seed(alg))
    solver = witness_solver(alg, rand(rng, UInt32))
    G = monodromy_system(F)
    check_parameter_free(G, "`Witness`")
    x = monodromy_start_pair(G, rng).x
    projective = is_homogeneous(G)
    n = length(x)
    L = if alg.dimension == DimensionSpec.DIM
        rand_subspace(rng, n; codim = alg.k, linear = projective, through = x)
    else
        rand_subspace(rng, n; dim = alg.k + Int(projective), linear = projective, through = x)
    end
    result = monodromy_subspace(G, [x], L, solver, exec, rng)
    solver.warning && return_code(result) != MonodromyCode.SUCCESS && @warn(
        "Monodromy stopped with $(return_code(result)) before the trace test " *
            "passed: the witness set may be incomplete."
    )
    return WitnessSet(
        as_system(G), L, solutions(result);
        monodromy_stopped = return_code(result) != MonodromyCode.SUCCESS,
    )
end

function solve(
        F::CloneableSystem,
        L::LinearSubspace,
        alg::Witness{<:SliceSolver},
        exec::AbstractExecutor = Threaded(),
    )::WitnessSet
    F = as_system(F)
    check_parameter_free(F, "`Witness`")
    return witness_set(F, L, Random.MersenneTwister(algorithm_seed(alg)), alg, exec)
end

solve(
    ::CloneableSystem, ::LinearSubspace, ::Witness{<:Monodromy},
    ::AbstractExecutor = Threaded(),
) = throw(
    ArgumentError(
        "`Witness` with a `Monodromy` solver draws its own subspace. To intersect " *
            "with a given subspace `L` from known points, use " *
            "`solve(F, sols, L, Monodromy())`.",
    ),
)

function witness_set(
        F::System, L::LinearSubspace, rng::Random.MersenneTwister,
        alg::Witness{<:SliceSolver}, exec::AbstractExecutor,
    )::WitnessSet
    return WitnessSet(F, L, witness_init(F, L, rng, alg, exec))
end

function solve(
        W::WitnessSet,
        L::LinearSubspace,
        alg::Witness = Witness(),
        exec::AbstractExecutor = Threaded(),
    )::WitnessSet
    check_subspace_pair(W.F, W.L, L)
    if W.geometry == Geometry.PROJECTIVE && !is_linear(L)
        error(
            "The given space is an affine linear subspace (b ≠ 0). Expected a " *
                "linear subspace since the given witness set is projective.",
        )
    end
    rng = Random.MersenneTwister(algorithm_seed(alg))
    R = arrived_points(
        move_witness_points(W.F, W.R, W.L, L, rng, W.geometry, ComplexF64[], alg, exec),
    )
    U = isempty(W.undecided) ? W.undecided : arrived_points(
            move_witness_points(
                W.F, W.undecided, W.L, L, rng, W.geometry, ComplexF64[], alg, exec,
            ),
        )
    lost = degree(W) - length(R)
    lost > 0 && @warn(
        "$lost of $(degree(W)) witness point(s) did not arrive at the new " *
            "subspace as distinct nonsingular solutions: the moved witness set is " *
            "incomplete."
    )
    lost_undecided = length(W.undecided) - length(U)
    lost_undecided > 0 && @warn(
        "$lost_undecided of $(length(W.undecided)) undecided point(s) did not " *
            "arrive at the new subspace as distinct nonsingular solutions and were " *
            "dropped."
    )
    return WitnessSet(
        W.F, convert(LinearSubspace{ComplexF64}, L), R;
        geometry = is_linear(L) ? W.geometry : Geometry.AFFINE, undecided = U,
        undecided_queries = W.undecided_queries, lost_paths = W.lost_paths + lost,
        monodromy_stopped = W.monodromy_stopped,
    )
end

"""
    TraceTestCode.CONCLUSIVE
    TraceTestCode.POINT_LOST

How a [`trace_test`](@ref) ended: `CONCLUSIVE` when every witness point reached
both translates and the residual was computed, `POINT_LOST` when a witness point
did not arrive at a translate as a distinct nonsingular solution, so no residual
exists.
"""
@enumx TraceTestCode::Int8 begin
    CONCLUSIVE
    POINT_LOST
end

"""
    TraceTestResult

The outcome of [`trace_test`](@ref): its [`return_code`](@ref), a
[`TraceTestCode`](@ref), and, when [`has_trace_test`](@ref) holds, the
[`trace_residual`](@ref).
"""
struct TraceTestResult
    code::TraceTestCode.T
    residual::Float64
end

return_code(t::TraceTestResult)::TraceTestCode.T = t.code

"""
    has_trace_test(t::TraceTestResult) -> Bool

Whether the trace test is conclusive, so that [`trace_residual`](@ref) exists.
"""
has_trace_test(t::TraceTestResult)::Bool = t.code == TraceTestCode.CONCLUSIVE

"""
    trace_residual(t::TraceTestResult) -> Float64

The relative deviation of the three barycenters from a line: the smallest over
the largest singular value of the trace matrix, which vanishes for a complete
witness set. Throws an `ArgumentError` unless [`has_trace_test`](@ref) holds.
"""
function trace_residual(t::TraceTestResult)::Float64
    has_trace_test(t) || throw(
        ArgumentError(
            "a witness point did not arrive at a translate, so the trace test has " *
                "no residual; check `has_trace_test(t)` first.",
        ),
    )
    return t.residual
end

function Base.show(io::IO, t::TraceTestResult)
    if has_trace_test(t)
        print(io, "TraceTestResult: residual ", t.residual)
    else
        print(io, "TraceTestResult: ", t.code)
    end
    return
end

"""
    trace_test(W::WitnessSet, alg::Witness = Witness(), exec = Threaded()) -> TraceTestResult

Trace test of the witness set `W`: move its points to two parallel translates of
its subspace on `exec`, and compare the three barycenters. The
[`trace_residual`](@ref) of the returned [`TraceTestResult`](@ref) is their relative
deviation from a line, the smallest over the largest singular value of the trace
matrix. It vanishes for a complete witness set; in floating point it is small but
nonzero, so compare it against a tolerance. When a witness point does not reach a
translate as a distinct nonsingular solution, nothing shows the set complete: the return code is
`TraceTestCode.POINT_LOST` and there is no residual.

`alg` supplies the `seed` of the moves, and its solver their tracker and endgame
options; the same seed reproduces the same trace regardless of the state of the global
random number generator. Throws an `ArgumentError` for a witness set without
points.

[^LRS18]: Leykin, Rodriguez, Sottile. "Trace test." Arnold Math. J. 4.1 (2018).
"""
function trace_test(
        W::WitnessSet, alg::Witness = Witness(), exec::AbstractExecutor = Threaded(),
    )::TraceTestResult
    L₀ = W.L
    F = W.F
    S₀ = W.R
    isempty(S₀) && throw(ArgumentError("the trace test needs a witness set with points."))
    rng = Random.MersenneTwister(algorithm_seed(alg))

    # One chart for the witness points and both translates, so the barycenters compare.
    chart = W.geometry == Geometry.PROJECTIVE ?
        randn(rng, ComplexF64, nvariables(F)) : ComplexF64[]
    S₀c = if W.geometry == Geometry.PROJECTIVE
        map(S₀) do s
            y = ComplexF64.(s)
            on_chart!(y, chart)
            return y
        end
    else
        S₀
    end

    s₀ = sum(S₀c)
    v = randn(rng, ComplexF64, codim(L₀))
    L₁ = translate(L₀, v)
    L₋₁ = translate(L₀, -v)

    lost = TraceTestResult(TraceTestCode.POINT_LOST, NaN)
    R₁ = arrived_points(move_witness_points(F, S₀, L₀, L₁, rng, W.geometry, chart, alg, exec))
    length(R₁) == degree(W) || return lost
    R₋₁ = arrived_points(move_witness_points(F, S₀, L₀, L₋₁, rng, W.geometry, chart, alg, exec))
    length(R₋₁) == degree(W) || return lost

    s₁ = sum(R₁)
    s₋₁ = sum(R₋₁)

    M = [reshape(s₋₁, :, 1) reshape(s₀, :, 1) reshape(s₁, :, 1); ones(ComplexF64, 1, 3)]
    return TraceTestResult(TraceTestCode.CONCLUSIVE, trace_colinearity(M))
end
