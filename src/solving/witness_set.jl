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
    WitnessSet(F, L, points)

Store the points `points` of `V(F) ∩ L` as a witness set. `F` is the system,
`L` the (affine) linear subspace, and `points` the witness points (only the
nonsingular solutions are kept).
"""
struct WitnessSet{S <: System} <: AbstractResult
    F::S
    L::LinearSubspace{ComplexF64}
    # only non-singular witness points
    R::Vector{Vector{ComplexF64}}
    geometry::Geometry.T
    # set by `decompose`; UNKNOWN until decided
    irreducibility::Irreducibility.T
end

function WitnessSet(
        F::System,
        L::LinearSubspace,
        R::Vector{Vector{ComplexF64}};
        geometry::Geometry.T = witness_geometry(F, L),
        irreducibility::Irreducibility.T = Irreducibility.UNKNOWN,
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

function Base.show(io::IO, W::WitnessSet)
    print(io, "Witness set for dimension $(dim(W)) of degree $(degree(W))")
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

"""
    Membership(; atol, rtol, options...)

Decide whether a point lies on the variety a [`WitnessSet`](@ref) describes, by
moving the witness points to a subspace through the query point.

## Options

* `atol = 1e-14`, `rtol = sqrt(eps())`: a moved witness point `y` equals the query
  point `x` when their infinity-norm distance is below
  `max(atol, rtol * norm(x, Inf))`. For a projective witness set `x` and `y` are
  representatives on one fixed affine chart, so the test does not depend on the
  scaling of the query. Non-negative.
* `options...`: the [`CommonOptions`](@ref) keywords. The default
  `endgame_options` differ from `EndgameOptions()`: `max_endgame_steps = 100`,
  `max_endgame_extended_steps = 100` and `singular_cond = 1e12`, so a witness move
  that degenerates (the query point is not on the component) fails fast instead
  of grinding through the full endgame.
"""
struct Membership <: AbstractAlgorithm
    common::CommonOptions
    atol::Float64
    rtol::Float64
end

function Membership(;
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(;
            max_endgame_steps = 100, max_endgame_extended_steps = 100,
            singular_cond = 1.0e12,
        ),
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
    )
    check_point_tolerances(atol, rtol)
    return Membership(
        CommonOptions(tracker_options, endgame_options, seed, show_progress),
        Float64(atol), Float64(rtol),
    )
end

# ── Internal primitives ──────────────────────────────────────────────────────

@noinline solve_witness_cache(cache::PathSolveCache)::Result = CommonSolve.solve!(cache)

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

# One tracker of a witness move: `ExtrinsicSubspaceHomotopy` from `L_start` to
# `L_target`, on the affine chart `c·x = 1` in the projective setting, where the
# ambient system is positive-dimensional. The `HomotopyEvaluator` type firewall
# erases the homotopy type, so both branches build the same concrete
# `EndgameTracker`.
struct MoveBuilder{A, B}
    F::System
    L_start::LinearSubspace{A}
    L_target::LinearSubspace{B}
    gamma::ComplexF64
    chart::Vector{ComplexF64}
    geometry::Geometry.T
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function (b::MoveBuilder)()::EndgameTracker
    base = ExtrinsicSubspaceHomotopy(b.F, b.L_start, b.L_target; gamma = b.gamma)
    b.geometry == Geometry.PROJECTIVE || return endgame_tracker(
        base, b.tracker_options, b.endgame_options,
    )
    return endgame_tracker(
        AffineChartHomotopy(base, b.chart), b.tracker_options, b.endgame_options,
    )
end

builds_independent_workers(::MoveBuilder)::Bool = true

# Projective start points are representatives, rescaled onto the chart before
# tracking.
struct MoveWork{A, B} <: PathWork{PathResult}
    builder::MoveBuilder{A, B}
    starts::Vector{Vector{ComplexF64}}
end

function (w::MoveWork)(eg::EndgameTracker, i::Int)::PathResult
    x₀ = FSVec{ComplexF64}(w.starts[i])
    w.builder.geometry == Geometry.PROJECTIVE && on_chart!(x₀, w.builder.chart)
    track!(eg, x₀)
    return PathResult(eg; path_number = 0, start_solution = Vector{ComplexF64}(x₀))
end


# Move a set of witness points from the subspace `L_start` to `L_target`, in
# ambient coordinates. Returns the nonsingular endpoints in start order. The gamma
# perturbation only rescales the linear equations by a unit complex, which
# preserves the start solution set (the start points stay exact).
function move_witness_points(
        F::System,
        starts::AbstractVector{<:AbstractVector},
        L_start::LinearSubspace,
        L_target::LinearSubspace,
        rng::Random.MersenneTwister,
        geometry::Geometry.T,
        chart::Vector{ComplexF64},
        tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
        exec::AbstractExecutor,
    )::Vector{Vector{ComplexF64}}
    gamma = random_gamma(rng)
    c = geometry == Geometry.PROJECTIVE ?
        (isempty(chart) ? randn(rng, ComplexF64, nvariables(F)) : chart) :
        ComplexF64[]
    builder = MoveBuilder(
        F, L_start, L_target, gamma, c, geometry, tracker_options, endgame_options,
    )
    work = MoveWork(builder, [ComplexF64.(s) for s in starts])
    prs = map_paths(
        exec, WorkerPool{EndgameTracker}(builder), work, 1:length(starts), NoReport(),
        NoStop(),
    )
    return [solution(pr) for pr in prs if is_success(pr) && is_nonsingular(pr)]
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

Move the witness set `W` to the new linear subspace `L`.

`F` may be a [`System`](@ref), a single polynomial or a vector of polynomials, and
must be parameter-free; fix the values first with [`fix_parameters`](@ref): the
parameters are substituted into `F` and the returned witness set stores the
resulting parameter-free system.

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
        F::Union{System, PolynomialInput},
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
        F::Union{System, PolynomialInput},
        alg::Witness{<:Monodromy},
        exec::AbstractExecutor = Threaded(),
    )::WitnessSet
    rng = Random.MersenneTwister(algorithm_seed(alg))
    reseeded = reseed(alg.solver, rand(rng, UInt32))
    solver = algorithm_show_progress(alg) ? reseeded : without_progress(reseeded)
    G = monodromy_system(F, solver)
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
    return WitnessSet(G, L, solutions(result))
end

function solve(
        F::Union{System, PolynomialInput},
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
    ::Union{System, PolynomialInput}, ::LinearSubspace, ::Witness{<:Monodromy},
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
    R = move_witness_points(
        W.F, W.R, W.L, L, Random.MersenneTwister(algorithm_seed(alg)), W.geometry,
        ComplexF64[], algorithm_tracker_options(alg), algorithm_endgame_options(alg),
        exec,
    )
    return WitnessSet(
        W.F, convert(LinearSubspace{ComplexF64}, L), R;
        geometry = is_linear(L) ? W.geometry : Geometry.AFFINE,
    )
end

# ── Trace test ───────────────────────────────────────────────────────────────

"""
    trace_test(W::WitnessSet, alg::Witness = Witness(), exec = Threaded()) -> Float64

Trace test of the witness set `W`: move its points to two parallel translates of
its subspace on `exec`, and return the relative deviation of the three
barycenters from a line, the smallest over the largest singular value of the
trace matrix. It vanishes for a complete witness set; in floating point it is
small but nonzero, so compare it against a tolerance. When a witness point does
not reach a translate, nothing shows the set complete and `Inf` is returned, so a
test that accepts on a small value rejects it.

`alg` supplies the `tracker_options`, `endgame_options` and `seed` of the moves;
the same seed reproduces the same trace regardless of the state of the global
random number generator. Throws an `ArgumentError` for a witness set without
points.

[^LRS18]: Leykin, Rodriguez, Sottile. "Trace test." Arnold Math. J. 4.1 (2018).
"""
function trace_test(
        W::WitnessSet, alg::Witness = Witness(), exec::AbstractExecutor = Threaded(),
    )::Float64
    L₀ = W.L
    F = W.F
    S₀ = W.R
    isempty(S₀) && throw(ArgumentError("the trace test needs a witness set with points."))
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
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

    R₁ = move_witness_points(
        F, S₀, L₀, L₁, rng, W.geometry, chart, tracker_options, endgame_options, exec,
    )
    length(R₁) == degree(W) || return Inf
    R₋₁ = move_witness_points(
        F, S₀, L₀, L₋₁, rng, W.geometry, chart, tracker_options, endgame_options,
        exec,
    )
    length(R₋₁) == degree(W) || return Inf

    s₁ = sum(R₁)
    s₋₁ = sum(R₋₁)

    # Columns are the barycenters at t = -1, 0, 1; the top n rows should be
    # collinear (constant "velocity"), so the smallest singular value vanishes.
    M = [reshape(s₋₁, :, 1) reshape(s₀, :, 1) reshape(s₁, :, 1); ones(ComplexF64, 1, 3)]
    singvals = LA.svdvals(M)
    return singvals[3] / singvals[1]
end

# ── Membership ───────────────────────────────────────────────────────────────

"""
    membership(p, W::WitnessSet, alg = Membership(), exec = Threaded())
    membership(P::AbstractVector{<:AbstractVector}, W::WitnessSet, alg = Membership(),
               exec = Threaded())

Test whether the point `p` (resp. each point in `P`) lies on the algebraic set
encoded by the witness set `W`. Returns a `Bool` (resp. a `Vector{Bool}`).
For a projective witness set the query points are projective representatives
(any scaling). `alg` carries every setting, the point tolerances included; see
[`Membership`](@ref).
"""
function membership(
        p::AbstractVector{<:Number}, W::WitnessSet,
        alg::Membership = Membership(), exec::AbstractExecutor = Threaded(),
    )::Bool
    return first(membership([Vector{ComplexF64}(p)], W, alg, exec))
end

# Per-task membership state: a cloned evaluator for the cheap residual reject
# plus an IntrinsicSubspaceHomotopy/EndgameTracker pair for the witness-point
# moves. Intrinsic unconditionally (one concrete type, no runtime dispatch):
# the extrinsic system `[F; A x − b]` is singular at the start points when
# `dim(W.L) <= codim(W.L)` (the junk-removal regime), so its tracks die at the
# start and report false negatives. The intrinsic form `x = A(t) v + a(t)` is
# well conditioned in every dim/codim regime. For a projective witness set the
# homotopy runs the system on the affine chart `chart` (the sliced projective
# system is square only on a chart).
struct MembershipState
    evaluator::SystemEvaluator
    homotopy::IntrinsicSubspaceHomotopy
    tracker::EndgameTracker
    y0::FSVec{ComplexF64}
    y::FSVec{ComplexF64}
    u_buf::FSVec{ComplexF64}
    amb_buf::FSVec{ComplexF64}
    # per-query scratch: the query point, its FSVec view for the evaluator,
    # the scale-gauge point, an empty parameter vector, and (projective only)
    # a witness-point chart-representative buffer
    xc::Vector{ComplexF64}
    xc_fs::FSVec{ComplexF64}
    gauge::FSVec{ComplexF64}
    p_empty::FSVec{ComplexF64}
    q_chart::Vector{ComplexF64}
end

function MembershipState(
        F::System, L::LinearSubspace{ComplexF64}, geometry::Geometry.T,
        chart::Vector{ComplexF64}, gamma::ComplexF64,
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
    )
    m, n = size(F)
    ev = clone_system_evaluator(F)
    hom_ev = geometry == Geometry.PROJECTIVE ?
        SystemEvaluator(AffineChartSystem(ev, chart)) : ev
    homotopy = IntrinsicSubspaceHomotopy(hom_ev, L, L; gamma = gamma)
    tracker = endgame_tracker(homotopy, tracker_options, endgame_options)
    return MembershipState(
        ev, homotopy, tracker,
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, size(homotopy)[2])),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        zeros(ComplexF64, n),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(ComplexF64[]),
        zeros(ComplexF64, n),
    )
end

# One membership query: cheap residual reject, then build a generic subspace
# L_x through x with the same dimension as W.L, move the witness points there,
# and check whether x is among the endpoints. In the projective case L_x is
# linear through the ray of x, and all comparisons happen on the chart.
# `R` carries this query's pre-drawn randomness (drawn in the driver off the
# seeded rng, so serial and threaded runs are bit-identical); it is consumed
# (mutated) here. `A`/`b` are allocated fresh per query on purpose:
# `LinearSubspace` keeps them by reference and the homotopy reads the stored
# subspace during tracking, so they must not be buffer-reused.
function membership_query(
        st::MembershipState, W::WitnessSet, chart::Vector{ComplexF64},
        x0::Vector{ComplexF64}, x::AbstractVector{<:Number},
        R::Matrix{ComplexF64}, atol::Float64, rtol::Float64,
    )::Bool
    n = length(st.xc)
    length(x) == n || throw(
        DimensionMismatch("query point has length $(length(x)), expected $n"),
    )
    copyto!(st.xc, x)
    # A projective query is replaced by its chart representative up front, so
    # every rescaling of x runs the same query below up to rounding.
    W.geometry == Geometry.PROJECTIVE && on_chart!(st.xc, chart)
    k = codim(W.L)

    # First check: is x approximately on V(F)? (`x0` gauges the scale of F.)
    scale = LA.norm(st.xc, Inf)
    @. st.gauge = scale * x0
    evaluate!(st.y0, st.evaluator, st.gauge, st.p_empty)
    copyto!(st.xc_fs, st.xc)
    evaluate!(st.y, st.evaluator, st.xc_fs, st.p_empty)
    LA.norm(st.y, Inf) > 1.0e-2 * LA.norm(st.y0, Inf) && return false

    if W.geometry == Geometry.PROJECTIVE
        A = orthonormal_rows_through!(R, st.xc)
        b = zeros(ComplexF64, k)
    else
        A = orthonormal_rows(R)
        b = A * st.xc
    end
    L_x = LinearSubspace(ExtrinsicDescription(A, b; orthonormal = true))
    set_subspaces!(st.homotopy, W.L, L_x)

    rad = max(atol, LA.norm(st.xc, Inf) * rtol)
    for q0 in W.R
        # Affine: q0 is used read-only, no copy. Projective: rescale a copy
        # onto the chart. `q` may alias `st.q_chart`; the PathResult below
        # only stores it as start_solution and is discarded before the next
        # iteration mutates the buffer.
        q = if W.geometry == Geometry.PROJECTIVE
            copyto!(st.q_chart, q0)
            on_chart!(st.q_chart, chart)
            st.q_chart
        else
            q0
        end
        intrinsic_coordinates!(st.u_buf, st.homotopy, q, complex(1.0))
        track!(st.tracker, st.u_buf)
        pr = PathResult(st.tracker; path_number = 0, start_solution = q)
        is_success(pr) || continue
        ambient_coordinates!(st.amb_buf, st.homotopy, solution(pr), complex(0.0))
        vt_distance(InfNorm(), st.amb_buf, st.xc) < rad && return true
    end
    return false
end

function membership(
        P::AbstractVector{<:AbstractVector},
        W::WitnessSet{S},
        alg::Membership = Membership(),
        exec::AbstractExecutor = Threaded(),
    )::Vector{Bool} where {S <: System}
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
    show_progress = algorithm_show_progress(alg)
    rng = Random.MersenneTwister(algorithm_seed(alg))
    F = W.F
    n = size(F)[2]
    # A single chart shared by all queries so the compared representatives are
    # consistent (only used when W is projective).
    chart = W.geometry == Geometry.PROJECTIVE ? randn(rng, ComplexF64, n) : ComplexF64[]
    # Random point used to gauge the scale of F for the cheap first reject.
    x0 = LA.normalize!(randn(rng, ComplexF64, n))
    # One genericity perturbation shared by all queries and tasks, and one
    # pre-drawn random matrix per query (the only per-query randomness). Both
    # are drawn here in the driver, off `rng`, so threaded and serial runs
    # consume the same stream and produce bit-identical results.
    gamma = random_gamma(rng)
    k = codim(W.L)
    Rs = [randn(rng, ComplexF64, k, n) for _ in eachindex(P)]

    builder = MembershipBuilder(
        F, W.L, W.geometry, chart, gamma, tracker_options, endgame_options,
    )
    work = MembershipWork(builder, W, collect(P), chart, x0, Rs, alg.atol, alg.rtol)
    pool = WorkerPool{MembershipState}(builder)
    # The progress branch is taken once, so each call compiles against one
    # concrete report type instead of a union.
    return if show_progress
        progress = make_progress(length(P), "Testing membership: ")
        map_paths(exec, pool, work, 1:length(P), StepReport(progress), NoStop())
    else
        map_paths(exec, pool, work, 1:length(P), NoReport(), NoStop())
    end
end

struct MembershipBuilder
    F::System
    L::LinearSubspace{ComplexF64}
    geometry::Geometry.T
    chart::Vector{ComplexF64}
    gamma::ComplexF64
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

(b::MembershipBuilder)()::MembershipState = MembershipState(
    b.F, b.L, b.geometry, b.chart, b.gamma, b.tracker_options, b.endgame_options,
)

builds_independent_workers(::MembershipBuilder)::Bool = true

# Query `i` tests `points[i]` with the pre-drawn matrix `Rs[i]`.
struct MembershipWork{S <: System, V} <: PathWork{Bool}
    builder::MembershipBuilder
    W::WitnessSet{S}
    points::Vector{V}
    chart::Vector{ComplexF64}
    x0::Vector{ComplexF64}
    Rs::Vector{Matrix{ComplexF64}}
    atol::Float64
    rtol::Float64
end

(w::MembershipWork)(st::MembershipState, i::Int)::Bool = membership_query(
    st, w.W, w.chart, w.x0, w.points[i], w.Rs[i], w.atol, w.rtol,
)


# Orthonormalize the rows of `R` in place of a fresh matrix (the rowspace is
# preserved by the SVD).
function orthonormal_rows(R::Matrix{ComplexF64})::Matrix{ComplexF64}
    size(R, 1) == 0 && return R
    return Matrix(LA.svd(R).Vt)
end

# Project the rows of `R` off `x` (mutating `R`) and orthonormalize, giving
# `k` orthonormal rows annihilating `x` (`A x = 0`), so the linear subspace
# `{y | A y = 0}` passes through the ray of `x`. Requires `k < n`: the
# complement of `x` has dimension `n - 1`, so `k = n` rows would be rank
# deficient and the orthonormalized rows would no longer annihilate `x`.
function orthonormal_rows_through!(
        R::Matrix{ComplexF64}, x::Vector{ComplexF64},
    )::Matrix{ComplexF64}
    k, n = size(R)
    k == 0 && return R
    k < n || throw(
        ArgumentError(
            "cannot build $k orthonormal rows orthogonal to a point in dimension $n",
        ),
    )
    x̂ = x ./ LA.norm(x)
    R .-= (R * x̂) * x̂'
    return Matrix(LA.svd(R).Vt)
end
