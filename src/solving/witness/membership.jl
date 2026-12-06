## Membership: whether a point lies on the variety a witness set describes, by
## moving the witness points to a subspace through it, and the junk removal that
## drops witness points lying on a higher-dimensional witness set.

"""
    MembershipCode

The answer of one membership query, see [`membership`](@ref):
`MembershipCode.MEMBER` when a moved witness point reaches the query point,
`MembershipCode.NOT_MEMBER` when the point is off the system or every move ends
elsewhere, and `MembershipCode.UNDECIDED` when no move reaches it and at least one
failed (`is_failed`), so the query cannot rule it out.
"""
@enumx MembershipCode::Int8 begin
    MEMBER
    NOT_MEMBER
    UNDECIDED
end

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

function check_point_tolerances(atol::Real, rtol::Real)::Nothing
    check_option(atol >= 0, :atol, atol, "non-negative")
    check_option(rtol >= 0, :rtol, rtol, "non-negative")
    return nothing
end

# ── Membership ───────────────────────────────────────────────────────────────

"""
    membership(p, W::WitnessSet, alg = Membership(), exec = Threaded())
    membership(P::AbstractVector{<:AbstractVector}, W::WitnessSet, alg = Membership(),
               exec = Threaded())

Test whether the point `p` (resp. each point in `P`) lies on the algebraic set
encoded by the witness set `W`. Returns a [`MembershipCode`](@ref) (resp. one
per point): `MEMBER`, `NOT_MEMBER`, or `UNDECIDED` when a witness-point move
failed and none reached the point, so the query neither confirms nor rules it
out. Asking again with another `seed` usually decides it.
For a projective witness set the query points are projective representatives
(any scaling). `alg` carries every setting, the point tolerances included; see
[`Membership`](@ref).
"""
function membership(
        p::AbstractVector{<:Number}, W::WitnessSet,
        alg::Membership = Membership(), exec::AbstractExecutor = Threaded(),
    )::MembershipCode.T
    return first(membership([Vector{ComplexF64}(p)], W, alg, exec))
end

# Per-task membership state: a cloned evaluator for the cheap residual reject
# and the subspace worker that moves the witness points. The worker tracks in
# intrinsic coordinates unconditionally: the extrinsic system `[F; A x − b]` is
# singular at the start points when `dim(W.L) <= codim(W.L)` (the junk-removal
# regime), so its tracks die at the start and report false negatives, while the
# intrinsic form `x = A(t) v + a(t)` is well conditioned in every regime. For a
# projective witness set the worker runs the system on the affine chart of the
# route (the sliced projective system is square only on a chart).
struct MembershipState
    evaluator::SystemEvaluator
    mover::SubspaceWorkerState
    y0::FSVec{ComplexF64}
    y::FSVec{ComplexF64}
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
        route::SubspaceRoute, tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    )::MembershipState
    m, n = size(route.system)
    return MembershipState(
        clone_system_evaluator(route.system),
        subspace_worker(route, tracker_options, endgame_options),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        zeros(ComplexF64, n),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(ComplexF64[]),
        zeros(ComplexF64, n),
    )
end

# One membership query: cheap residual reject, then build a subspace L_x through
# x with the same dimension as W.L, move the witness points there, and check
# whether x is among the endpoints. In the projective case L_x is linear through
# the ray of x, and all comparisons happen on the chart.
# `R` carries this query's pre-drawn rows (drawn in the driver off the seeded
# rng, so serial and threaded runs are bit-identical). Affinely they are the rows
# of L_x, used as given: the intrinsic description the move reads is exact for
# any full-rank rows. Projectively they are projected off x, which mutates `R`.
# `A`/`b` are allocated fresh per query on purpose: `LinearSubspace` keeps them
# by reference and the homotopy reads the stored subspace during tracking, so
# they must not be buffer-reused.
function membership_query!(
        st::MembershipState, W::WitnessSet, chart::Vector{ComplexF64},
        x0::Vector{ComplexF64}, x::AbstractVector{<:Number},
        R::Matrix{ComplexF64}, atol::Float64, rtol::Float64,
    )::MembershipCode.T
    n = length(st.xc)
    length(x) == n || throw(
        DimensionMismatch("query point has length $(length(x)), expected $n"),
    )
    copyto!(st.xc, x)
    # A projective query is replaced by its chart representative up front, so
    # every rescaling of x runs the same query below up to rounding.
    W.geometry == Geometry.PROJECTIVE && on_chart!(st.xc, chart)

    # First check: is x approximately on V(F)? (`x0` gauges the scale of F.)
    scale = LA.norm(st.xc, Inf)
    @. st.gauge = scale * x0
    evaluate!(st.y0, st.evaluator, st.gauge, st.p_empty)
    copyto!(st.xc_fs, st.xc)
    evaluate!(st.y, st.evaluator, st.xc_fs, st.p_empty)
    LA.norm(st.y, Inf) > 1.0e-2 * LA.norm(st.y0, Inf) && return MembershipCode.NOT_MEMBER

    L_x = if W.geometry == Geometry.PROJECTIVE
        LinearSubspace(solution_space(orthonormal_rows_through!(R, st.xc), zeros(ComplexF64, size(R, 1))))
    else
        LinearSubspace(solution_space(R, R * st.xc))
    end
    set_subspaces!(st.mover.intrinsic, W.L, L_x)

    rad = max(atol, LA.norm(st.xc, Inf) * rtol)
    failed = false
    for (k, q0) in enumerate(W.R)
        # Projective witness points are rescaled onto the chart first.
        q = if W.geometry == Geometry.PROJECTIVE
            copyto!(st.q_chart, q0)
            on_chart!(st.q_chart, chart)
            st.q_chart
        else
            q0
        end
        pr = track_path!(st.mover, q, k)
        if is_failed(pr)
            failed = true
        elseif is_success(pr) && vt_distance(InfNorm(), solution(pr), st.xc) < rad
            return MembershipCode.MEMBER
        end
    end
    return failed ? MembershipCode.UNDECIDED : MembershipCode.NOT_MEMBER
end


function membership(
        P::AbstractVector{<:AbstractVector},
        W::WitnessSet{S},
        alg::Membership = Membership(),
        exec::AbstractExecutor = Threaded(),
    )::Vector{MembershipCode.T} where {S <: System}
    rng = Random.MersenneTwister(algorithm_seed(alg))
    n = size(W.F)[2]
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
    W.geometry == Geometry.PROJECTIVE || map!(orthonormal_rows, Rs, Rs)
    work = MembershipWork(
        W, collect(P), chart, x0, Rs, gamma, algorithm_tracker_options(alg),
        algorithm_endgame_options(alg), alg.atol, alg.rtol,
    )
    return run_membership(work, exec, algorithm_show_progress(alg))
end

# Query `i` tests `points[i]` with the pre-drawn matrix `Rs[i]`.
struct MembershipWork{S <: System, V} <: PathWork{MembershipCode.T}
    W::WitnessSet{S}
    points::Vector{V}
    route::SubspaceRoute
    x0::Vector{ComplexF64}
    Rs::Vector{Matrix{ComplexF64}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    atol::Float64
    rtol::Float64
end

MembershipWork(
    W::WitnessSet, P::Vector, chart::Vector{ComplexF64}, x0::Vector{ComplexF64},
    Rs::Vector{Matrix{ComplexF64}}, gamma::ComplexF64,
    tracker_options::TrackerOptions, endgame_options::EndgameOptions,
    atol::Float64, rtol::Float64,
) = MembershipWork(
    W, P, SubspaceRoute(W.F, W.L, W.L, chart, gamma, SubspaceCoords.INTRINSIC),
    x0, Rs, tracker_options, endgame_options, atol, rtol,
)

# Run every query of `work` on `exec`. Each caller draws the randomness of its
# queries first, in its own order.
function run_membership(
        work::MembershipWork, exec::AbstractExecutor, show_progress::Bool,
    )::Vector{MembershipCode.T}
    P = work.points
    pool = WorkerPool{MembershipState}()
    # The progress branch is taken once, so each call compiles against one
    # concrete report type instead of a union.
    return if show_progress
        progress = make_progress(length(P), "Testing membership: ")
        map_paths(exec, pool, work, 1:length(P), StepReport(progress), NoStop())
    else
        map_paths(exec, pool, work, 1:length(P), NoReport(), NoStop())
    end
end

path_worker(w::MembershipWork)::MembershipState =
    MembershipState(w.route, w.tracker_options, w.endgame_options)

(w::MembershipWork)(st::MembershipState, i::Int)::MembershipCode.T = membership_query!(
    st, w.W, w.route.chart, w.x0, w.points[i], w.Rs[i], w.atol, w.rtol,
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

# ── Membership within regeneration (structured subspace) ─────────────────────

# How often a pipeline re-asks an undecided membership query with fresh
# randomness before it sets the point aside as undecided.
const MEMBERSHIP_RETRIES = 2

# Re-ask the undecided entries of `codes`: `query(idx)` answers the points at
# `idx` with fresh randomness. A query that decides on the first attempt draws
# nothing here, so seeded runs without a failed path are unchanged.
function decide_membership!(query::Q, codes::Vector{MembershipCode.T})::Vector{MembershipCode.T} where {Q}
    for _ in 1:MEMBERSHIP_RETRIES
        idx = findall(==(MembershipCode.UNDECIDED), codes)
        isempty(idx) && break
        codes[idx] = query(idx)
    end
    return codes
end

# Whether each point of X lies on Y's variety. The query subspace through each
# point reuses X's linear equations (plus random rows) affinely; projectively its
# rows are drawn fresh per point and projected off it.
function is_contained(
        X::WitnessPoints, Y::WitnessSet, state::RegenerationState,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )::Vector{MembershipCode.T}
    P = solutions(X)
    (isempty(solutions(Y)) || isempty(P)) &&
        return fill(MembershipCode.NOT_MEMBER, length(P))
    codes = contained_codes(P, linear_subspace(X), Y, state, exec, atol, rtol)
    return decide_membership!(codes) do idx
        contained_codes(P[idx], linear_subspace(X), Y, state, exec, atol, rtol)
    end
end

function contained_codes(
        P::Vector{Vector{ComplexF64}}, LX::LinearSubspace, Y::WitnessSet,
        state::RegenerationState, exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )::Vector{MembershipCode.T}
    rng = state.rng
    n = ambient_dim(linear_subspace(Y))
    cY = codim(linear_subspace(Y))
    projective = Y.geometry == Geometry.PROJECTIVE
    Rs = if projective
        [randn(rng, ComplexF64, cY, n) for _ in P]
    else
        A = membership_matrix(LX, linear_subspace(Y), rng)
        fill(A, length(P))
    end
    chart = projective ? randn(rng, ComplexF64, n) : ComplexF64[]
    x0 = LA.normalize!(randn(rng, ComplexF64, n))
    gamma = random_gamma(rng)
    work = MembershipWork(
        Y, P, chart, x0, Rs, gamma, state.tracker_options, state.endgame_options,
        atol, rtol,
    )
    return run_membership(work, exec, false)
end

# Query-subspace matrix reusing X's rows: row 1 fixes u, the next `k` rows are
# random, the rest reuse X's linear equations. b is set per point as A·x.
function membership_matrix(
        LX::LinearSubspace, LY::LinearSubspace, rng::Random.MersenneTwister,
    )::Matrix{ComplexF64}
    n = ambient_dim(LY)
    cX = codim(LX)
    cY = codim(LY)
    k = cY - cX
    A = zeros(ComplexF64, cY, n)
    AX = extrinsic(LX).A
    A[1, n] = one(ComplexF64)
    for i in 2:(k + 1), j in 1:n
        A[i, j] = randn(rng, ComplexF64)
    end
    for i in 2:cX
        ℓ = k + i
        for j in 1:n
            A[ℓ, j] = AX[i, j]
        end
    end
    return A
end

# For witness sets sorted by decreasing dimension, drop from each set the points
# that are contained in any higher-dimensional set (junk points). A point no query
# can place is neither dropped nor kept as a witness point: it moves to the
# undecided points of its set. Undecided points a set already holds are tested the
# same way, so junk among them is dropped rather than reported as unresolved.
function remove_contained_points!(
        out::Vector{<:WitnessSet}, rng::Random.MersenneTwister,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )
    stable_sort!(out, dim_greater)
    for i in eachindex(out)
        Wi = out[i]
        P = [Wi.R; Wi.undecided]
        isempty(P) && continue
        keep = trues(length(P))
        undecided = [falses(length(Wi.R)); trues(length(Wi.undecided))]
        for j in 1:(i - 1)
            dim(out[j]) > dim(Wi) || continue
            idx = findall(keep)
            isempty(idx) && break
            query(sub) = membership(
                P[sub], out[j],
                Membership(; atol, rtol, show_progress = false, seed = rand(rng, UInt32)),
                exec,
            )
            codes = decide_membership!(query(idx)) do k
                query(idx[k])
            end
            for (k, code) in zip(idx, codes)
                code == MembershipCode.MEMBER && (keep[k] = false)
                code == MembershipCode.UNDECIDED && (undecided[k] = true)
            end
        end
        out[i] = WitnessSet(
            Wi.F, Wi.L, P[keep .& .!undecided]; geometry = Wi.geometry,
            undecided = P[keep .& undecided], undecided_queries = Wi.undecided_queries,
        )
    end
    return nothing
end
