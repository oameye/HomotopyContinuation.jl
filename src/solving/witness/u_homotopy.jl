## The u-homotopy of one regeneration step: the equations it rebuilds, and the
## tracking of the points off a hypersurface into the next codimension.

# ── Front-end plumbing ───────────────────────────────────────────────────────
#
# Regeneration rebuilds its equations instead of only evaluating them, so each
# front-end supplies the equations, the degree that sets the number of roots of
# unity, the deformation start equation and the hypersurface to seed from.

regeneration_equations(F::System)::Vector{Expression} = collect(expressions(F))

# Every equation must be a polynomial or a ratio of polynomials in the variables.
function check_regeneration_input(F::System, route::String)::Nothing
    vars = collect(variables(F))
    for f in expressions(F)
        (p, q) = num_den(f)
        !(is_polynomial(p, vars) && is_polynomial(q, vars)) && throw(
            ArgumentError(
                "$route needs equations that are polynomial or rational in the " *
                    "variables, but `$(f)` is neither. Clear the denominators " *
                    "first, or use a route that only evaluates the system.",
            ),
        )
    end
    return nothing
end

# Number of roots of unity the u-homotopy starts from.
u_degree(h::Expression, vars::AbstractVector{Expression})::Int =
    degree(first(num_den(h)), vars)

# Start equation of the u-homotopy: `u^d − 1` affinely, `u^d − ℓ^d` projectively,
# where `ℓ` keeps it homogeneous. Carrying the denominator of the equation it
# deforms into makes both endpoint systems singular on the same set.
u_start_equation(h::Expression, d::Int, u::Expression, one_or_ℓ)::Expression =
    (u^d - one_or_ℓ^d) / last(num_den(h))

# What the start equation `u^d − ℓ^d` subtracts, typed like the equations it
# joins: the linear form `Σ coeffs[j] xvars[j]` projectively, and `1` affinely,
# which is the plain `u^d − 1`. Real coefficients: the locus they must avoid is a
# proper subvariety, which meets `ℝⁿ` in measure zero.
function linear_form(
        ::Vector{Expression}, xvars::Vector{Expression}, coeffs::Vector{Float64},
    )::Expression
    isempty(coeffs) && return Expression(1)
    first_index = firstindex(coeffs)
    form = coeffs[first_index] * xvars[first_index]
    for j in (first_index + 1):lastindex(coeffs)
        form = form + coeffs[j] * xvars[j]
    end
    return form
end

# `u` starts on the `d`-th roots of `ℓ(p)^d` rather than of 1.
u_scaling(p::Vector{ComplexF64}, ℓ_coeffs::Vector{Float64})::ComplexF64 =
    isempty(ℓ_coeffs) ? one(ComplexF64) :
    sum(ℓ_coeffs[j] * p[j] for j in eachindex(ℓ_coeffs))

# What `_numerator_system` yields when the equation is already polynomial: there is
# no pole variety to drop points from.
struct NoDenominator end

drop_poles(::NoDenominator, R::Vector{Vector{ComplexF64}})::Vector{Vector{ComplexF64}} = R

# Runs `fn(numerator, denominator)` on the hypersurface whose witness set gives the
# witness set of `f = 0`. Whether there is a denominator is a property of `f`, not of
# its type.
function with_numerator_system(
        fn::F, f::Expression, h::System, vars::Vector{Expression},
    ) where {F}
    (p, q) = num_den(f)
    degree(q, vars) <= 0 && return fn(h, NoDenominator())
    return fn(
        System([p]; parameters = Expression[], variables = vars),
        System([q]; parameters = Expression[], variables = vars),
    )
end

# Relative distance to `V(Q)` below which a witness point counts as lying on it.
const POLE_DISTANCE_TOL = 1.0e-10

# Drop the points on the denominator variety `V(Q)`: the numerator vanishes there too,
# so the point is a pole of the equation and not a zero of it. Tested by the
# first-order distance `|q(r)| / ‖∇q(r)‖` relative to `‖r‖`, which is invariant under
# rescaling the equation or its denominator and, unlike the magnitude of `q`, keeps a
# zero that merely sits near a pole.
function drop_poles(
        Q::System, R::Vector{Vector{ComplexF64}},
    )::Vector{Vector{ComplexF64}}
    isempty(R) && return R
    m, n = size(Q)
    p_empty = FSVec{ComplexF64}(ComplexF64[])
    y = FSVec{ComplexF64}(zeros(ComplexF64, m))
    J = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    x = FSVec{ComplexF64}(zeros(ComplexF64, n))
    ev = clone_system_evaluator(Q)
    out = Vector{Vector{ComplexF64}}()
    for r in R
        x .= r
        evaluate_and_jacobian!(y, J, ev, x, p_empty)
        v = LA.norm(y, Inf)
        isfinite(v) || continue
        grad = euclidean_norm(view(J, 1, :))
        # Without a gradient there is no distance estimate, so only an exactly
        # vanishing denominator counts.
        d = grad > 0.0 ? v / grad : (iszero(v) ? 0.0 : Inf)
        d > POLE_DISTANCE_TOL * max(LA.norm(r, Inf), 1.0) && push!(out, r)
    end
    return out
end

# Mint a fresh variable not colliding with any name in `vars`.
function fresh_variable_name(vars::AbstractVector)::String
    names = Set(string(v) for v in vars)
    base = "u"
    name = base
    k = 0
    while name in names
        k += 1
        name = string("##", base, "_", k)
    end
    return name
end

fresh_variable(vars::Vector{V}) where {V} = V(fresh_variable_name(vars))
# An `Expression` is a tagged union, so its constructor does not take a name.
fresh_variable(vars::Vector{Expression})::Expression =
    variable(fresh_variable_name(vars))

# ── Intersection with a hypersurface ─────────────────────────────────────────

function intersect_all!(
        out, H, state::RegenerationState, exec::AbstractExecutor,
        atol::Float64, rtol::Float64,
    )
    i = state.i
    codim = state.codim
    Hᵢ = H[i]

    # enumerate reversely, so points can be added to already-processed sets
    for k in length(out):-1:1     # k = codim(out[k])
        Wₖ = out[k]
        if k < codim && k < i
            intersect_with_hypersurface!(Wₖ, Hᵢ, out[k + 1], state, exec, atol, rtol)
        elseif k < i
            intersect_with_hypersurface!(Wₖ, Hᵢ, state, exec, atol, rtol)
        end
    end
    return nothing
end

# Points of `W` already contained in `H` stay; the rest are removed from `W` and
# returned, to go up a codimension. A point no query can place goes up too: it
# must not remove a start path from the next codimension, and it is not a point of
# `V(Fᵢ) ∩ L`, so `W` cannot keep it. `W` counts it, since it may be missing a
# point there. The containment test must move H's own witness
# points along `system(H)` and check whether x lies on V(H). Passing the
# accumulated `state.Fᵢ` is wrong: H's points are not on V(Fᵢ), so the move starts
# off-variety and can land spuriously near x (false positive), mis-routing a point
# and dropping a whole component.
function points_off_hypersurface!(
        W::WitnessPoints, H::WitnessSet, state::RegenerationState,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )
    codes = is_contained(W, H, state, exec, atol, rtol)
    P = solutions(W)
    W.undecided_queries += count(==(MembershipCode.UNDECIDED), codes)
    member = codes .== MembershipCode.MEMBER
    P_next = P[.!member]
    keepat!(P, member)
    return P_next
end

# The largest codimension has no next witness set, so its points off `H` are
# dropped.
function intersect_with_hypersurface!(
        W::WitnessPoints, H::WitnessSet, state::RegenerationState,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )
    points_off_hypersurface!(W, H, state, exec, atol, rtol)
    return nothing
end

function intersect_with_hypersurface!(
        W::WitnessPoints, H::WitnessSet, X::WitnessPoints, state::RegenerationState,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )
    F = state.Fᵢ
    h = state.eqs[state.i]
    u = state.u
    vars = state.vars
    P_next = points_off_hypersurface!(W, H, state, exec, atol, rtol)
    isempty(P_next) && return nothing

    # Track P_next × (d-th roots of unity) through the u-homotopy.
    F₀, G₀, d = u_homotopy_systems(W, F, X, h, vars, u, state.ℓ)
    γ = random_gamma(state.rng)
    roots = ComplexF64[cis(2π * k / d) for k in 0:(d - 1)]
    # One chart for both endpoint systems and every task, so all the tracked
    # representatives are comparable. Empty means the route is affine.
    chart = state.geometry == Geometry.PROJECTIVE ?
        randn(state.rng, ComplexF64, size(F₀)[2]) : ComplexF64[]
    starts = Vector{ComplexF64}[
        u_start_point(p, ζ, chart, state.ℓ_coeffs) for p in P_next for ζ in roots
    ]
    work = UWork(
        StartTargetRoute(F₀, G₀, chart, γ), starts, state.tracker_options,
        state.endgame_options,
    )
    endpoints = map_paths(
        exec, WorkerPool{EndgameTracker}(), work, 1:length(starts), NoReport(), NoStop(),
    )
    for q in endpoints
        isempty(q) || push!(X, q)
    end
    return nothing
end

# The u-homotopy: the straight line between the two sliced endpoint systems, on
# the chart when the route is projective (both systems are homogeneous and one
# row short of square there). Start `i` is one (point, root-of-unity) pair, and
# every worker tracks the same homotopy with the same γ.
struct UWork{R <: StartTargetRoute} <: PathWork{Vector{ComplexF64}}
    route::R
    starts::Vector{Vector{ComplexF64}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

path_worker(w::UWork)::EndgameTracker =
    endgame_tracker(route_homotopy(w.route), w.tracker_options, w.endgame_options)

(w::UWork)(eg::EndgameTracker, i::Int)::Vector{ComplexF64} =
    track_u_root(eg, w.starts[i])

# Track one (point, root-of-unity) start through the u-homotopy. Returns the
# endpoint when it is a valid isolated intersection point, else an empty vector.
function track_u_root(
        eg::EndgameTracker, q0::Vector{ComplexF64},
    )::Vector{ComplexF64}
    track!(eg, FSVec{ComplexF64}(q0))
    pr = PathResult(eg; path_number = 0, start_solution = q0)
    if is_nonsingular(pr)
        q = solution(pr)
        # sanity: q must be trackable slightly back from t = 0
        code = track!(
            eg.tracker, FSVec{ComplexF64}(q), complex(0.0), complex(0.1),
        )
        code == TrackerCode.TRACKER_SUCCESS && return q
    end
    return ComplexF64[]
end

# The u-placeholder becomes a d-th root of 1 affinely, of `ℓ(p)^d` projectively.
# Charting afterwards rescales x and u together, which leaves `u^d = ℓ(x)^d` and
# the linear equations (all with `b = 0` here) satisfied.
function u_start_point(
        p::Vector{ComplexF64}, ζ::ComplexF64, chart::Vector{ComplexF64},
        ℓ_coeffs::Vector{Float64},
    )::Vector{ComplexF64}
    q0 = copy(p)
    q0[end] = u_scaling(p, ℓ_coeffs) * ζ
    isempty(chart) || on_chart!(q0, chart)
    return q0
end

# Deform the start equation into `h`, moving from W's type-1 subspace to X's
# type-2. Returns the two sliced ambient endpoint systems and the degree `d`.
function u_homotopy_systems(
        W::WitnessPoints, F::System, X::WitnessPoints, h, vars, u, ℓ,
    )
    d = u_degree(h, vars)
    h0 = u_start_equation(h, d, u, ℓ)
    eqs = expressions(F)

    L = linear_subspace_u(W)      # start: u free
    K = linear_subspace(X)        # target: u = c

    F₀ = sliced_system([eqs; h0], collect(vars), L, ComplexF64[], empty(vars), CompileMode.INTERPRETED)
    G₀ = sliced_system([eqs; h], collect(vars), K, ComplexF64[], empty(vars), CompileMode.INTERPRETED)
    return F₀, G₀, d
end
