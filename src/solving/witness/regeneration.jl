## u-regeneration.
#
# Computes witness supersets for `V(F)` equation-by-equation, following the
# u-regeneration algorithm of Duff, Leykin and Rodriguez
# (https://arxiv.org/abs/2206.02869). Returns one `WitnessSet` per codimension
# WITHOUT decomposing into irreducible components (a witness *superset*); use
# `decompose` for the irreducible decomposition.
#
# Notes:
# * The deformation equation is `u^d - 1` (`u^d - ℓ^d` for homogeneous input, so
#   that it stays homogeneous), divided by the denominator of the equation it
#   deforms into so both endpoint systems have the same poles.
# * Every `slice(System, L)` is the ambient `sliced_system` (`[F; A x − b]`).
# * The intersection u-homotopy is a `StraightLineHomotopy` between two sliced
#   ambient systems; the fill-up runs `MonodromySolver` and the membership test
#   runs on the subspace worker that moves witness points.

# ── WitnessPoints: an undecomposed witness superset during regeneration ───────

"""
    WitnessPoints(L, Lᵤ, R)

Internal container used by [`Regeneration`](@ref). Stores witness points `R`
together with the two flag subspaces used by u-regeneration: `L` sets `u = c`
(type 2), `Lᵤ` leaves `u` free (type 1), and the number of its points whose
containment in a later hypersurface no membership query could decide.
"""
mutable struct WitnessPoints
    L::LinearSubspace{ComplexF64}
    Lᵤ::LinearSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
    undecided_queries::Int
end

WitnessPoints(L::LinearSubspace{ComplexF64}, Lᵤ::LinearSubspace{ComplexF64}, R::Vector{Vector{ComplexF64}}) =
    WitnessPoints(L, Lᵤ, R, 0)

linear_subspace(W::WitnessPoints) = W.L
linear_subspace_u(W::WitnessPoints) = W.Lᵤ
solutions(W::WitnessPoints) = W.R
codim(W::WitnessPoints)::Int = dim(W.L)
dim(W::WitnessPoints)::Int = codim(W.L)
degree(W::WitnessPoints)::Int = length(W.R)
Base.push!(W::WitnessPoints, p::Vector{ComplexF64}) = push!(W.R, p)

# A set is kept while it holds witness points or reports an undecided query, so
# the report survives a set that lost every point.
has_points(W::WitnessPoints)::Bool = degree(W) > 0 || W.undecided_queries > 0
has_points(W::WitnessSet)::Bool =
    degree(W) > 0 || !isempty(W.undecided) || W.undecided_queries > 0

# Strip the u coordinate from the points and the u-column from the subspace,
# projecting a WitnessPoints in (n+1)-space back to an n-space WitnessSet.
function u_transform(W::WitnessPoints, F::System, geometry::Geometry.T)::WitnessSet
    E = extrinsic(W.Lᵤ)
    E2 = ExtrinsicDescription(E.A[:, 1:(end - 1)], E.b; orthonormal = false)
    strip(P) = Vector{ComplexF64}[p[1:(end - 1)] for p in P]
    return WitnessSet(
        F, LinearSubspace(E2), strip(W.R); geometry, undecided_queries = W.undecided_queries,
    )
end

# ── Flag construction ────────────────────────────────────────────────────────

# Build the flag of (type-2, type-1) subspace pairs from a base subspace `L₀` in
# n-space. For index `i` this drops the first `i-1` rows of the base and, for
# type 2, prepends the equation `u = c`. A linear `L₀` takes `c = 0`, so the whole
# flag stays linear and the u-regeneration runs projectively.
const FlagPair = Tuple{LinearSubspace{ComplexF64}, LinearSubspace{ComplexF64}}

# Both stacks are built against `ComplexF64` zeros, so the flag is `ComplexF64`
# whatever `L₀`'s element type is; `map` cannot see that through the constructor.
function get_flag(
        iter, L₀::LinearSubspace, rng::Random.MersenneTwister,
    )::Vector{FlagPair}
    A₀ = extrinsic(L₀).A          # orthonormal rows
    b₀ = extrinsic(L₀).b
    n = size(A₀, 1) + 1
    m = size(A₀, 2)

    # type 1: no condition on u (last column zero)
    Aᵤ = [A₀ zeros(ComplexF64, n - 1)]
    bᵤ = b₀
    # type 2: prepend the equation u = c
    c = is_linear(L₀) ? zero(ComplexF64) : randn(rng, ComplexF64)
    A = [zeros(ComplexF64, 1, m) one(ComplexF64); A₀ zeros(ComplexF64, n - 1)]
    b = [c; b₀]

    return map(iter) do i
        # `i > n - 1` leaves no rows: an empty range, not a wrapped one.
        idx = i <= n - 1 ? (i:(n - 1)) : (n:(n - 1))
        Eᵤ = ExtrinsicDescription(Aᵤ[idx, :], bᵤ[idx]; orthonormal = true)
        Lᵤ = LinearSubspace(Eᵤ)
        rows = [1; idx .+ 1]
        E = ExtrinsicDescription(A[rows, :], b[rows]; orthonormal = true)
        L = LinearSubspace(E)
        return (L, Lᵤ)
    end
end

function initialize_witness_sets(
        codim::Int, n::Int, rng::Random.MersenneTwister, geometry::Geometry.T,
    )::Vector{WitnessPoints}
    # A projective slice needs one more ambient dimension than an affine one to
    # cut out the same projective dimension.
    affine = geometry == Geometry.AFFINE
    d = affine ? 1 : 2
    L₀ = d == n ? LinearSubspace(zeros(ComplexF64, 0, n)) :
        rand_subspace(rng, n; dim = d, linear = !affine)
    flag = get_flag(1:codim, L₀, rng)
    out = Vector{WitnessPoints}(undef, length(flag))
    for (i, (L, Lᵤ)) in enumerate(flag)
        out[i] = WitnessPoints(L, Lᵤ, Vector{Vector{ComplexF64}}())
    end
    return out
end

# Witness set of each hypersurface `f_i = 0` on the seed subspace `L`. A rational
# equation goes through its numerator, minus the zeros that are poles of it.
function initialize_hypersurfaces(
        F::System, vars::Vector{Expression}, L::LinearSubspace,
        rng::Random.MersenneTwister, exec::AbstractExecutor,
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
    )::Vector{WitnessSet{System}}
    fs = expressions(F)
    hyper_alg = Witness(
        TotalDegree(; tracker_options = tracker_options, endgame_options = endgame_options);
        show_progress = false,
    )
    out = Vector{WitnessSet{System}}(undef, length(fs))
    for i in eachindex(fs)
        h = System([fs[i]]; parameters = empty(vars), variables = vars)
        out[i] = with_numerator_system(fs[i], h, vars) do G, Q
            R = witness_init(G, L, rng, hyper_alg, exec)
            WitnessSet(h, L, drop_poles(Q, R))
        end
    end
    return out
end

# ── Regeneration state ───────────────────────────────────────────────────────

# The data of one regeneration step: the sorted equations, the step `i` and the
# system `Fᵢ` of the equations regenerated so far, and what every step shares.
struct RegenerationState{P, V}
    eqs::Vector{P}            # sorted equations (in vars incl. u)
    vars::Vector{V}
    u::V
    i::Int
    codim::Int
    Fᵢ::System
    # Homogeneous input is regenerated projectively: the flag stays linear, the
    # deformation equation is `u^d − ℓ^d` for the linear form `ℓ` (so it is
    # homogeneous too), and every homotopy runs on an affine chart.
    geometry::Geometry.T
    ℓ::P
    ℓ_coeffs::Vector{Float64}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    # Every draw below a regeneration route comes off this one stream, so the
    # route's `seed` alone determines the result.
    rng::Random.MersenneTwister
end

# A tighter singular-condition threshold than the global default, so points lying
# on a higher-dimensional component (ill-conditioned at t = 0) are rejected as
# singular by the u-homotopy instead of collected as spurious isolated points.
const REGENERATION_ENDGAME = EndgameOptions(;
    max_endgame_steps = 100, max_endgame_extended_steps = 100, singular_cond = 1.0e12,
)

equation_by_equation_monodromy(tracker_options::TrackerOptions) = Monodromy(;
    trace_test = true, parameter_sampler = weighted_normal, tracker_options,
    show_progress = false, warning = false,
)

"""
    EquationSorting

How [`Regeneration`](@ref) orders the equations before regenerating:
`EquationSorting.UNSORTED` keeps the given order, `EquationSorting.BY_DEGREE`
sorts by increasing degree, and `EquationSorting.RANDOMIZED` sorts by decreasing
degree before replacing the equations by a random upper-triangular combination.
"""
@enumx EquationSorting::Int8 begin
    UNSORTED
    BY_DEGREE
    RANDOMIZED
end

function regeneration_sortperm(H, sorted::EquationSorting.T)::Vector{Int}
    if sorted === EquationSorting.BY_DEGREE
        return stable_sortperm(Int[degree(h) for h in H], isless)
    elseif sorted === EquationSorting.RANDOMIZED
        return stable_sortperm(Int[degree(h) for h in H], isgreater_than)
    else
        return collect(eachindex(H))
    end
end

"""
    Regeneration(; sorted, max_codim, monodromy, atol, rtol, options...)

Solve a system equation by equation and return a [`WitnessSet`](@ref) for every
dimension, without decomposing into irreducible components (a witness *superset*).

Every equation must be polynomial or rational in the variables. A rational
equation is handled through its numerator, and numerator zeros that are poles of
the equation are dropped.

## Options

* `sorted = EquationSorting.BY_DEGREE`: the [`EquationSorting`](@ref) choosing how
  the equations are ordered; `EquationSorting.RANDOMIZED` is not available for
  homogeneous input.
* `max_codim = -1`: the largest codimension computed; `-1` means no bound. At
  least `-1`.
* `monodromy`: the [`Monodromy`](@ref) that fills up every witness superset. Its
  loops track with its `tracker_options` in its `coords`, and its
  `show_progress`, `catch_interrupt` and `warning` apply to every fill-up. This
  algorithm fixes its `permutations`, `trace_test`, `target_solutions_count`,
  `equivalence_classes`, `unique_points_atol` and `unique_points_rtol`: the
  fill-up runs trace-tested loops and identifies points by `atol` and `rtol`. As
  for every nested algorithm, its `seed` is replaced by seeds drawn from this
  algorithm's `seed`. The default is `Monodromy(; trace_test = true,
  parameter_sampler = weighted_normal, tracker_options, show_progress = false,
  warning = false)` with this algorithm's `tracker_options`.
* `atol = 1e-14`, `rtol = sqrt(eps())`: two points closer than
  `max(atol, rtol * ‖x‖∞)` in the infinity norm are the same point. Non-negative.
* `options...`: the [`CommonOptions`](@ref) keywords of the regeneration
  homotopies; `show_progress` draws the codimension bar. The default `endgame_options` are `EndgameOptions(;
  max_endgame_steps = 100, max_endgame_extended_steps = 100, singular_cond =
  1e12)`, which reject points on a higher-dimensional component as singular.
"""
struct Regeneration{M <: Monodromy} <: AbstractAlgorithm
    common::CommonOptions
    monodromy::M
    sorted::EquationSorting.T
    # `-1` means no bound.
    max_codim::Int
    atol::Float64
    rtol::Float64
end

function Regeneration(;
        sorted::EquationSorting.T = EquationSorting.BY_DEGREE,
        max_codim::Int = -1,
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        tracker_options::TrackerOptions = TrackerOptions(),
        monodromy::Monodromy = equation_by_equation_monodromy(tracker_options),
        endgame_options::EndgameOptions = REGENERATION_ENDGAME,
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
    )
    check_option(max_codim >= -1, :max_codim, max_codim, "at least -1")
    check_point_tolerances(atol, rtol)
    return Regeneration(
        CommonOptions(tracker_options, endgame_options, seed, show_progress),
        monodromy, sorted, max_codim, atol, rtol,
    )
end

reseed(alg::Regeneration, seed::UInt32) = Regeneration(
    with_seed(alg.common, seed), alg.monodromy, alg.sorted, alg.max_codim, alg.atol,
    alg.rtol,
)

# ── regeneration ─────────────────────────────────────────────────────────────

"""
    solve(F, alg::Regeneration, exec = Threaded())

Solve `F = 0` equation-by-equation and return a [`WitnessSet`](@ref) for every
dimension without decomposing into irreducible components (a witness
*superset*). Based on the u-regeneration algorithm of Duff, Leykin and
Rodriguez (https://arxiv.org/abs/2206.02869).

`F` may be a [`System`](@ref), a single polynomial or a vector of polynomials,
and must be parameter-free; fix the values first with [`fix_parameters`](@ref).
Every equation must be polynomial or rational in the variables of `F`. A rational
equation is handled through its numerator, and the zeros of the numerator that
are poles of the equation are dropped.

See [`Regeneration`](@ref) for the options. Every random choice descends from its
`seed`, so the same `seed` gives the same witness supersets regardless of the
state of the global random number generator.
"""
function solve(
        F::S,
        alg::Regeneration,
        exec::AbstractExecutor = Threaded(),
    )::Vector{WitnessSet{S}} where {S <: System}
    sorted = alg.sorted
    max_codim = alg.max_codim
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
    monodromy = alg.monodromy
    show_progress = algorithm_show_progress(alg)
    seed = algorithm_seed(alg)
    atol = alg.atol
    rtol = alg.rtol
    nparameters(F) == 0 || throw(
        ArgumentError(
            "`regeneration` requires a parameter-free system, but the system has " *
                "$(nparameters(F)) parameter(s). Fix them first with " *
                "`fix_parameters(F, p)`.",
        ),
    )
    check_regeneration_input(F, "`regeneration`")
    rng = Random.MersenneTwister(seed)

    xvars = collect(variables(F))
    vars = copy(xvars)
    n = nvariables(F)         # ambient dimension
    c = size(F)[1]            # number of equations
    geometry = is_homogeneous(F) ? Geometry.PROJECTIVE : Geometry.AFFINE
    check_regeneration_sorted(sorted, geometry)
    # A projective variety of codimension k lives in the ambient space with one
    # dimension spent on the cone direction.
    expected_max_codim = min(c, n - (geometry == Geometry.PROJECTIVE))
    codim = if max_codim >= 0 && max_codim < expected_max_codim
        # compute one extra codim so spurious points can be removed
        max_codim + 1
    else
        expected_max_codim
    end

    # u-regeneration adds a fresh variable u to F
    u = fresh_variable(vars)
    push!(vars, u)

    # witness supersets, out[k] for codimension k
    out = initialize_witness_sets(codim, n, rng, geometry)

    # witness sets for each hypersurface f_i = 0 on the seed subspace
    H = initialize_hypersurfaces(
        F, vars, linear_subspace(out[1]), rng, exec,
        tracker_options, endgame_options,
    )

    eqs = regeneration_equations(F)
    if sorted !== EquationSorting.UNSORTED
        σ = regeneration_sortperm(H, sorted)
        eqs = eqs[σ]
        H = H[σ]
    end
    if sorted === EquationSorting.RANDOMIZED
        eqs = randomize_equations(eqs, rng)
        # The combination is upper triangular with generic coefficients, so
        # `V(eqs[i:end])` is unchanged and the sorted degrees still hold; the
        # hypersurface witness sets that seeded the sort are not.
        H = initialize_hypersurfaces(
            System(eqs; parameters = empty(vars), variables = vars),
            vars, linear_subspace(out[1]), rng, exec,
            tracker_options, endgame_options,
        )
    end

    # The deformation equation `u^d − ℓ^d` must be homogeneous in the projective
    # case, so `1` is replaced by a generic linear form.
    ℓ_coeffs = geometry == Geometry.PROJECTIVE ? randn(rng, n) : Float64[]
    ℓ = linear_form(eqs, xvars, ℓ_coeffs)

    # core loop: intersect all current witness sets with each hypersurface
    progress = show_progress ? make_progress(c, "Regenerating witness sets: ") :
        NoProgress()
    for i in 1:c
        if i == 1
            for p in solutions(H[1])
                push!(out[1], p)
            end
        else
            F_prev = System(
                eqs[1:(i - 1)]; parameters = empty(vars), variables = vars,
            )
            intersect_state = RegenerationState(
                eqs, vars, u, i, codim, F_prev, geometry, ℓ, ℓ_coeffs,
                tracker_options, endgame_options, rng,
            )
            intersect_all!(out, H, intersect_state, exec, atol, rtol)
            Fᵢ = System(eqs[1:i]; parameters = empty(vars), variables = vars)
            fill_state = RegenerationState(
                eqs, vars, u, i, codim, Fᵢ, geometry, ℓ, ℓ_coeffs,
                tracker_options, endgame_options, rng,
            )
            fill_up!(out, monodromy, fill_state, exec, atol, rtol)
        end
        next_progress!(progress)
    end
    pop!(vars)

    if max_codim >= 0 && max_codim < expected_max_codim
        pop!(out)   # drop the extra codim used to remove spurious points
    end

    filter!(has_points, out)
    isempty(out) && return WitnessSet{S}[]

    result = WitnessSet{S}[u_transform(W, F, geometry) for W in out]
    # Junk removal: a codim-k witness superset can pick up points where its
    # slice crosses a higher-dimensional component; those points lie on that
    # higher-dimensional witness set and are removed here.
    remove_contained_points!(result, rng, exec, atol, rtol)
    filter!(has_points, result)
    return result
end

# Replace the sorted equations by a random upper-triangular combination of
# themselves. `V(eqs[i:end])` is preserved for every `i`, so the regeneration
# still sees the same flag of varieties, but each equation now has the top degree.
function randomize_equations(
        eqs::Vector{P}, rng::Random.MersenneTwister,
    )::Vector{P} where {P}
    c = length(eqs)
    out = Vector{P}(undef, c)
    for i in 1:c
        form = convert(P, randn(rng) * eqs[i])
        for j in (i + 1):c
            form = form + randn(rng) * eqs[j]
        end
        out[i] = form
    end
    return out
end

function check_regeneration_sorted(
        sorted::EquationSorting.T, geometry::Geometry.T,
    )::Nothing
    (sorted === EquationSorting.RANDOMIZED && geometry == Geometry.PROJECTIVE) && throw(
        ArgumentError(
            "`EquationSorting.RANDOMIZED` is not available for a homogeneous " *
                "system: a random combination of the equations is not homogeneous " *
                "unless they all have the same degree.",
        ),
    )
    return nothing
end

solve(
    F::Union{CompositionSystem, FixedParameterSystem}, alg::Regeneration,
    exec::AbstractExecutor = Threaded(),
) = solve(as_system(F), alg, exec)

# ── Fill up witness supersets via monodromy ──────────────────────────────────

# Run a stage's `Monodromy` with the loop options `opts` the stage overrides and
# a seed the stage draws, through MonodromySolver + monodromy_solve!.
function monodromy_with_options(
        F::System, X::AbstractVector{<:AbstractVector}, L::LinearSubspace,
        monodromy::Monodromy, opts::MonodromyOptions, exec::AbstractExecutor,
        seed::UInt32,
    )::MonodromyResult
    cp = convert(LinearSubspace{ComplexF64}, L)
    # `monodromy_solve!` seeds its loops from `seed`; the solver's chart takes a
    # tagged stream off the same seed so the two do not share draws.
    return with_monodromy_solver(
        F, cp, opts, algorithm_tracker_options(monodromy), monodromy.coords,
        tagged_rng(seed, 0x0000_0001), X,
    ) do MS
        monodromy_solve!(MS, X, cp, monodromy, seed, exec)
    end
end

function fill_up!(
        out, monodromy::Monodromy, state::RegenerationState, exec::AbstractExecutor,
        atol::Float64, rtol::Float64,
    )
    Fᵢ = state.Fᵢ
    for W in out
        if dim(W) > 0 && degree(W) > 0
            opts = regeneration_monodromy_options(monodromy.options, W, atol, rtol)
            res = monodromy_with_options(
                Fᵢ, W.R, linear_subspace(W), monodromy, opts, exec,
                rand(state.rng, UInt32),
            )
            W.R = nsolutions(res) == 0 ? Vector{Vector{ComplexF64}}() :
                unique_points(
                    solutions(res); distance = opts.distance,
                    triangle_inequality = opts.triangle_inequality,
                    atol = opts.unique_points_atol,
                    rtol = opts.unique_points_rtol,
                )
        end
    end
    return nothing
end

# The witness points of one component are a trace-tested loop with no permutations;
# every other option is the caller's. The target count allows a little slack in case
# a singular solution slips through.
regeneration_monodromy_options(
    M::MonodromyOptions, W, atol::Float64, rtol::Float64,
) = with_fields(
    M,
    (
        permutations = false, trace_test = true,
        target_solutions_count = Int(floor(1.5 * degree(W))),
        # Regeneration owns witness-point identity.  Monodromy is an internal
        # discovery engine here, so it must use the same fixed tolerance policy
        # as the surrounding regeneration/intersection algorithm.
        unique_points_atol = atol,
        unique_points_rtol = rtol,
        # Internal regeneration is computing an actual witness set, not a
        # symmetry quotient. Group actions may still be present in the caller's
        # standalone monodromy configuration, but they must not alter witness
        # cardinality here.
        equivalence_classes = false,
    ),
)
