## Witness sets.
#
# A witness set for a `d`-dimensional component of `V(F)` is the finite set
# `V(F) ∩ L`, where `L` is a generic affine linear subspace of dimension `d`
# (codimension `n - d`). Its cardinality is the degree of the component.
#
# Design: stay in AMBIENT coordinates and append the linear equations
# `A·x − b` of `L` to the system (rather than slicing `F(x)` into intrinsic
# coordinates `F(A·v + b)`). This reuses the existing machinery directly:
#   * initialization  → build the square system `[F; A·x − b]` and reuse the
#                        ordinary total-degree `solve`.
#   * moving a set     → `ExtrinsicSubspaceHomotopy` (ambient coordinates, so
#                        witness points need no coordinate conversion).
# The linear block `A` is orthonormal (guaranteed by `ExtrinsicDescription`),
# which keeps the combined Jacobian `[J_F; A]` well conditioned.

# ── WitnessSet type ──────────────────────────────────────────────────────────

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

"""
    Geometry.AFFINE
    Geometry.PROJECTIVE

Where the points of a [`WitnessSet`](@ref) live. A homogeneous system cut by a
linear subspace has projective points, which are tracked as representatives on a
random affine chart.
"""
@enumx Geometry::Int8 begin
    AFFINE
    PROJECTIVE
end

witness_geometry(F::System, L::LinearSubspace)::Geometry.T =
    is_linear(L) && is_homogeneous(F) ? Geometry.PROJECTIVE : Geometry.AFFINE

"""
    WitnessSet(F, L, points; undecided = [], undecided_queries = 0)

Store the points `points` of `V(F) ∩ L` as a witness set. `F` is the system,
`L` the (affine) linear subspace, and `points` the witness points (only the
nonsingular solutions are kept). `undecided` holds points of `V(F) ∩ L` whose
place a membership query could not decide, see [`undecided_points`](@ref); they
are not witness points and do not count towards the degree. `undecided_queries`
counts the points of this slice that a hypersurface query could not place, see
[`undecided_queries`](@ref).
"""
struct WitnessSet{S <: System} <: AbstractResult
    F::S
    L::LinearSubspace{ComplexF64}
    # only non-singular witness points
    R::Vector{Vector{ComplexF64}}
    geometry::Geometry.T
    # set by `decompose`; UNKNOWN until decided
    irreducibility::Irreducibility.T
    undecided::Vector{Vector{ComplexF64}}
    undecided_queries::Int
end

function WitnessSet(
        F::System,
        L::LinearSubspace,
        R::Vector{Vector{ComplexF64}};
        geometry::Geometry.T = witness_geometry(F, L),
        irreducibility::Irreducibility.T = Irreducibility.UNKNOWN,
        undecided::Vector{Vector{ComplexF64}} = Vector{ComplexF64}[],
        undecided_queries::Int = 0,
    )
    # A parametric system would fail deep inside membership/moves (the
    # evaluator is called with an empty parameter vector); fail fast here.
    nparameters(F) == 0 || throw(
        ArgumentError(
            "a `WitnessSet` requires a parameter-free system, but the system has " *
                "$(nparameters(F)) parameter(s). Fix them first with " *
                "`fix_parameters(F, p)`.",
        ),
    )
    return WitnessSet(
        F, convert(LinearSubspace{ComplexF64}, L), R, geometry, irreducibility,
        undecided, undecided_queries,
    )
end

# ── Accessors ────────────────────────────────────────────────────────────────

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

function Base.show(io::IO, W::WitnessSet)
    print(io, "Witness set for dimension $(dim(W)) of degree $(degree(W))")
    u = length(W.undecided)
    u > 0 && print(io, " and $u undecided point(s)")
    q = W.undecided_queries
    q > 0 && print(io, ", $q undecided hypersurface quer$(q == 1 ? "y" : "ies")")
    return
end

# ── rank / corank ────────────────────────────────────────────────────────────

"""
    rank(F::System; rng = Random.default_rng())

Numerically estimate the rank of the Jacobian of `F` at a random point drawn
from `rng`.
"""
function LA.rank(F::System; rng::Random.AbstractRNG = Random.default_rng())::Int
    m, n = size(F)
    u = FSVec{ComplexF64}(zeros(ComplexF64, m))
    U = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    x = FSVec{ComplexF64}(randn(rng, ComplexF64, n))
    p = FSVec{ComplexF64}(ComplexF64[])
    evaluate_and_jacobian!(u, U, clone_system_evaluator(F), x, p)
    return LA.rank(Matrix(U))
end

"""
    corank(F::System, rng = Random.default_rng())

Numerically estimate the corank `nvariables(F) - rank(F)` of `F`, an upper
bound on the dimension of `V(F)`.
"""
corank(F::System, rng::Random.AbstractRNG = Random.default_rng())::Int =
    nvariables(F) - LA.rank(F; rng = rng)

# The solvers that intersect with a subspace by solving the sliced system.
const SliceSolver = Union{TotalDegree, Polyhedral}

"""
    Witness(solver = TotalDegree(); dim, codim, seed, show_progress, tracker_options,
            endgame_options)

Compute a [`WitnessSet`](@ref) for a system by intersecting it with a random
linear subspace of complementary dimension, or move an existing witness set to a
new subspace.

`solver` is the algorithm of the underlying intersection, [`TotalDegree`](@ref)
or [`Polyhedral`](@ref), and carries the tracker and endgame options of that
intersection. With a [`Monodromy`](@ref) solver the witness points are found by
tracking loops of subspaces from one point of the component, which avoids the
paths of a full solve. This needs `dim` or `codim`, since the rank only bounds the
dimension. The loops stop on a trace test, and a run that ends without passing it
warns that the witness set may be incomplete; [`trace_test`](@ref) checks a
witness set afterwards.

## Options

* `dim = -1`, `codim = -1`: the dimension (resp. codimension) of the component of
  interest; with neither, the dimension is estimated from the rank of the system.
* `seed`: the `UInt32` every random choice descends from, including the seed of
  `solver`. Random by default.
* `show_progress = true`: let `solver` draw its progress bar; `false` silences it.
* `tracker_options = TrackerOptions()`, `endgame_options = EndgameOptions()`: the
  options of the move `solve(W, L, alg)` of an existing witness set, the only route
  that tracks with them; the intersection tracks with those of `solver`.
"""
# `-1` marks an unset dimension: both unset means the dimension is estimated from
# the rank of the system.
struct Witness{S <: Union{SliceSolver, Monodromy}} <: AbstractAlgorithm
    common::CommonOptions
    dim::Int
    codim::Int
    solver::S
end

function Witness(
        solver::Union{SliceSolver, Monodromy} = TotalDegree();
        dim::Int = -1,
        codim::Int = -1,
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )
    solver isa Monodromy && dim < 0 && codim < 0 && throw(
        ArgumentError(
            "`Witness` with a `Monodromy` solver needs the `dim` or `codim` of " *
                "the component of interest.",
        ),
    )
    return Witness(
        CommonOptions(tracker_options, endgame_options, seed, show_progress),
        dim, codim, solver,
    )
end

reseed(alg::Witness, seed::UInt32) =
    Witness(with_seed(alg.common, seed), alg.dim, alg.codim, alg.solver)

# ── Internal primitives ──────────────────────────────────────────────────────

@noinline solve_witness_cache(cache::SolveCache)::Result = CommonSolve.solve!(cache)

# Initialize witness points: solve `V(F) ∩ L` by appending the linear equations
# of `L` to `F` and running the ordinary total-degree solve. Returns the
# nonsingular witness points. For projective problems a random affine chart is
# appended so the combined system is square.
function witness_init(
        F::System,
        L::LinearSubspace,
        rng::Random.MersenneTwister,
        alg::Witness{<:SliceSolver},
        exec::AbstractExecutor,
    )::Vector{Vector{ComplexF64}}
    chart = witness_geometry(F, L) == Geometry.PROJECTIVE ?
        random_affine_chart(rng, F) : ComplexF64[]
    # The inner seed descends from `rng`, so one `Witness` seed reproduces the
    # subspace and the solve together.
    reseeded = reseed(alg.solver, rand(rng, UInt32))
    solver = algorithm_show_progress(alg) ? reseeded : without_progress(reseeded)
    res = solve_witness_cache(init_witness_slice(F, L, chart, solver, exec))
    return [solution(pr) for pr in results(res; singularity = Singularity.NONSINGULAR)]
end

init_witness_slice(
    F::System, L::LinearSubspace, chart::Vector{ComplexF64},
    solver::TotalDegree, exec::AbstractExecutor,
) = init_sliced_total_degree(F, L, chart, solver, exec)

# The polyhedral route rebuilds the sliced system and redraws its own chart, so
# the chart above is unused there.
init_witness_slice(
    F::System, L::LinearSubspace, ::Vector{ComplexF64},
    solver::Polyhedral, exec::AbstractExecutor,
) = CommonSolve.init(F, L, solver, exec)

# Move a set of witness points from the subspace `L_start` to `L_target` on the
# subspace route, in the coordinates every subspace route picks
# (`SubspaceCoords.AUTO`: intrinsic when `dim(L_start) <= codim(L_start)`), on the
# affine chart `c·x = 1` in the projective setting, where the ambient system is
# positive-dimensional. Projective start points are representatives, rescaled
# onto the chart before tracking. Returns one path result per start, in start
# order, so a point that does not arrive is counted. The gamma perturbation only
# rescales the linear equations by a unit complex, which preserves the start
# solution set (the start points stay exact).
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
    route = SubspaceRoute(
        F, convert(LinearSubspace{ComplexF64}, L_start),
        convert(LinearSubspace{ComplexF64}, L_target), c, gamma, coords,
    )
    plan = TrackingPlan(route, points, alg)
    prs = map_paths(
        exec, WorkerPool{SubspaceWorkerState}(), plan, 1:length(points), NoReport(),
        NoStop(),
    )
    return Result(prs, length(points), algorithm_seed(alg))
end

# The distinct endpoints of a move that arrived as witness points, in start
# order. An endpoint the endgame did not flag singular is a witness point even
# when it lies within the cluster tolerance of a singular one. Two regular paths
# ending on one point mean that a path jumped, so one copy is kept and the
# caller counts the other as lost.
function arrived_points(res::Result)::Vector{Vector{ComplexF64}}
    R = Vector{ComplexF64}[
        solution(pr) for pr in path_results(res) if is_success(pr) && !pr.singular
    ]
    isempty(R) && return R
    return unique_points(R; atol = DEFAULT_CLUSTER_ATOL, rtol = DEFAULT_CLUSTER_RTOL)
end

# ── Constructing witness sets ────────────────────────────────────────────────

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
set keeps one copy of a shared endpoint and a warning counts the lost points.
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
    dim, codim = alg.dim, alg.codim
    rng = Random.MersenneTwister(algorithm_seed(alg))
    n = nvariables(F)
    projective = is_homogeneous(F)
    if dim < 0 && codim < 0
        variety_dim = corank(F, rng) - (projective ? 1 : 0)
    elseif codim >= 0
        variety_dim = n - codim - (projective ? 1 : 0)
    else
        variety_dim = dim
    end
    variety_dim < 0 && throw(
        ArgumentError(
            "The variety has negative dimension $variety_dim (V(F) is empty).",
        ),
    )
    # dim(L) = n - variety_dim, i.e. codim(L) = variety_dim. A zero-dimensional
    # variety is sliced with the whole space (codim-0 subspace).
    L = variety_dim == 0 ? full_subspace(n) :
        rand_subspace(rng, n; codim = variety_dim, linear = projective)
    # `rng` and not a fresh one from `seed`: the chart drawn downstream must be
    # independent of the `L` just drawn from the same stream.
    return witness_set(F, L, rng, alg, exec)
end

# One point of the component, a random subspace of complementary dimension
# through it, and loops of subspaces from there.
function solve(
        F::CloneableSystem,
        alg::Witness{<:Monodromy},
        exec::AbstractExecutor = Threaded(),
    )::WitnessSet
    rng = Random.MersenneTwister(algorithm_seed(alg))
    reseeded = reseed(alg.solver, rand(rng, UInt32))
    solver = algorithm_show_progress(alg) ? reseeded : without_progress(reseeded)
    G = monodromy_system(F)
    check_parameter_free(G, "`Witness`")
    x = monodromy_start_pair(G, rng).x
    projective = is_homogeneous(G)
    # The subspace takes the dimensions complementary to the component's.
    n = length(x)
    L = if alg.codim < 0
        rand_subspace(rng, n; codim = alg.dim, linear = projective, through = x)
    elseif alg.dim < 0
        rand_subspace(rng, n; dim = alg.codim + Int(projective), linear = projective, through = x)
    else
        throw(ArgumentError("Both `dim` and `codim` specified; give exactly one."))
    end
    result = monodromy_subspace(G, [x], L, solver, exec, rng)
    solver.warning && return_code(result) != MonodromyCode.SUCCESS && @warn(
        "Monodromy stopped with $(return_code(result)) before the trace test " *
            "passed: the witness set may be incomplete."
    )
    return WitnessSet(as_system(G), L, solutions(result))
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

# Loops need a point on the given subspace to start from.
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
    # The undecided points are points of `V(F) ∩ L` too, so they move along.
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
        undecided_queries = W.undecided_queries,
    )
end

# ── Trace test ───────────────────────────────────────────────────────────────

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
    # Read only when `code` is `CONCLUSIVE`.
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

`alg` supplies the `tracker_options`, `endgame_options` and `seed` of the moves;
the same seed reproduces the same trace regardless of the state of the global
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

    # In the projective setting we fix a single affine chart `c` and place all
    # witness points (and both translated sets) on it, so the barycenters are
    # comparable representatives.
    # An empty chart is the no-chart sentinel, as everywhere else here, so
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

    # Columns are the barycenters at t = -1, 0, 1; the top n rows should be
    # collinear (constant "velocity"), so the smallest singular value vanishes.
    M = [reshape(s₋₁, :, 1) reshape(s₀, :, 1) reshape(s₁, :, 1); ones(ComplexF64, 1, 3)]
    singvals = LA.svdvals(M)
    return TraceTestResult(TraceTestCode.CONCLUSIVE, singvals[3] / singvals[1])
end
