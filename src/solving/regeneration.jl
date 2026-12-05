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
#   ambient systems; the fill-up and membership steps reuse the existing
#   `ExtrinsicSubspaceHomotopy` and `MonodromySolver`.

# ── WitnessPoints: an undecomposed witness superset during regeneration ───────

"""
    WitnessPoints(L, Lᵤ, R)

Internal container used by [`Regeneration`](@ref). Stores witness points `R`
together with the two flag subspaces used by u-regeneration: `L` sets `u = c`
(type 2), `Lᵤ` leaves `u` free (type 1).
"""
mutable struct WitnessPoints
    L::LinearSubspace{ComplexF64}
    Lᵤ::LinearSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
end

linear_subspace(W::WitnessPoints) = W.L
linear_subspace_u(W::WitnessPoints) = W.Lᵤ
solutions(W::WitnessPoints) = W.R
codim(W::WitnessPoints)::Int = dim(W.L)
dim(W::WitnessPoints)::Int = codim(W.L)
degree(W::WitnessPoints)::Int = length(W.R)
Base.push!(W::WitnessPoints, p::Vector{ComplexF64}) = push!(W.R, p)

# Strip the u coordinate from the points and the u-column from the subspace,
# projecting a WitnessPoints in (n+1)-space back to an n-space WitnessSet.
function u_transform(
        W::WitnessPoints,
    )::Tuple{Vector{Vector{ComplexF64}}, LinearSubspace{ComplexF64}}
    L = W.Lᵤ
    E = extrinsic(L)
    A, b = E.A, E.b
    E2 = ExtrinsicDescription(A[:, 1:(end - 1)], b; orthonormal = false)
    P = [p[1:(end - 1)] for p in W.R]
    return P, LinearSubspace(E2)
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

# `SystemShape` changes as equations accumulate, so one mutable state cannot
# carry a fixed concrete `Fᵢ` type across the whole loop. Instead, construct a
# fresh immutable state at each phase boundary. The outer loop pays one dynamic
# dispatch after `System(...)` chooses its runtime shape; homotopy construction
# and all tracking then specialize on a fully concrete state.
struct RegenerationState{P, V, S <: System}
    eqs::Vector{P}            # sorted equations (in vars incl. u)
    vars::Vector{V}
    u::V
    i::Int
    codim::Int
    Fᵢ::S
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

@noinline function intersect_regeneration_phase!(
        out::Vector{WitnessPoints}, H::Vector{W},
        eqs::Vector{P}, vars::Vector{V}, u::V,
        i::Int, codim::Int, F_prev::S,
        geometry::Geometry.T, ℓ::P, ℓ_coeffs::Vector{Float64},
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
        rng::Random.MersenneTwister,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )::Nothing where {W <: WitnessSet, P, V, S <: System}
    state = RegenerationState(
        eqs, vars, u, i, codim, F_prev, geometry, ℓ, ℓ_coeffs,
        tracker_options, endgame_options, rng,
    )
    intersect_all!(out, H, state, exec, atol, rtol)
    return nothing
end

@noinline function fill_regeneration_phase!(
        out::Vector{WitnessPoints}, monodromy_options::MonodromyOptions,
        eqs::Vector{P}, vars::Vector{V}, u::V,
        i::Int, codim::Int, Fᵢ::S,
        geometry::Geometry.T, ℓ::P, ℓ_coeffs::Vector{Float64},
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
        rng::Random.MersenneTwister,
        show_monodromy_progress::Bool, exec::AbstractExecutor,
        atol::Float64, rtol::Float64,
    )::Nothing where {P, V, S <: System}
    state = RegenerationState(
        eqs, vars, u, i, codim, Fᵢ, geometry, ℓ, ℓ_coeffs,
        tracker_options, endgame_options, rng,
    )
    fill_up!(out, monodromy_options, state, show_monodromy_progress, exec, atol, rtol)
    return nothing
end

# A tighter singular-condition threshold than the global default, so points lying
# on a higher-dimensional component (ill-conditioned at t = 0) are rejected as
# singular by the u-homotopy instead of collected as spurious isolated points.
const REGENERATION_ENDGAME = EndgameOptions(;
    max_endgame_steps = 100, max_endgame_extended_steps = 100, singular_cond = 1.0e12,
)

equation_by_equation_monodromy() =
    Monodromy(; trace_test = true, parameter_sampler = weighted_normal)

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
* `monodromy = Monodromy(; trace_test = true, parameter_sampler =
  weighted_normal)`: the [`Monodromy`](@ref) whose loop, symmetry, stopping and
  deduplication options run the fill-up of every witness superset. This algorithm
  fixes their `permutations`, `trace_test`, `target_solutions_count`,
  `equivalence_classes`, `unique_points_atol` and `unique_points_rtol`: the
  fill-up runs trace-tested loops and identifies points by `atol` and `rtol`. The
  fill-up tracks with this algorithm's `tracker_options`, draws its seed from this
  algorithm's `seed`, shows progress by `show_monodromy_progress` and picks its
  coordinates itself, so the `tracker_options`, `seed`, `show_progress`, `coords`,
  `catch_interrupt`, `warning`, `variables` and `parameters` of `monodromy` are not
  read.
* `atol = 1e-14`, `rtol = sqrt(eps())`: two points closer than
  `max(atol, rtol * ‖x‖∞)` in the infinity norm are the same point. Non-negative.
* `show_monodromy_progress = false`: draw the bar of every monodromy fill-up.
* `options...`: the [`CommonOptions`](@ref) keywords; `show_progress` draws the
  codimension bar. The default `endgame_options` are `EndgameOptions(;
  max_endgame_steps = 100, max_endgame_extended_steps = 100, singular_cond =
  1e12)`, which reject points on a higher-dimensional component as singular.
"""
struct Regeneration{MO <: MonodromyOptions} <: AbstractAlgorithm
    common::CommonOptions
    monodromy::MO
    show_monodromy_progress::Bool
    sorted::EquationSorting.T
    # `-1` means no bound.
    max_codim::Int
    atol::Float64
    rtol::Float64
end

function Regeneration(;
        sorted::EquationSorting.T = EquationSorting.BY_DEGREE,
        max_codim::Int = -1,
        monodromy::Monodromy = equation_by_equation_monodromy(),
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        show_monodromy_progress::Bool = false,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = REGENERATION_ENDGAME,
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
    )
    check_option(max_codim >= -1, :max_codim, max_codim, "at least -1")
    check_point_tolerances(atol, rtol)
    return Regeneration(
        CommonOptions(tracker_options, endgame_options, seed, show_progress),
        monodromy.options, show_monodromy_progress, sorted, max_codim, atol, rtol,
    )
end

function check_point_tolerances(atol::Real, rtol::Real)::Nothing
    check_option(atol >= 0, :atol, atol, "non-negative")
    check_option(rtol >= 0, :rtol, rtol, "non-negative")
    return nothing
end

"""
    Intersection(; monodromy, atol, rtol, options...)

Intersect a [`WitnessSet`](@ref) with another witness set or with a hypersurface,
by one regeneration step followed by a monodromy fill-up.

## Options

* `monodromy`, `atol`, `rtol`, `show_monodromy_progress`: as for
  [`Regeneration`](@ref), with the same defaults; `show_monodromy_progress`
  draws the bar of the fill-up.
* `options...`: the [`CommonOptions`](@ref) keywords, with the default
  `endgame_options` of [`Regeneration`](@ref) and `show_progress = false`. One
  regeneration step renders no bar of its own: `show_progress` applies to the
  witness set computed for a hypersurface argument.
"""
struct Intersection{MO <: MonodromyOptions} <: AbstractAlgorithm
    common::CommonOptions
    monodromy::MO
    show_monodromy_progress::Bool
    atol::Float64
    rtol::Float64
end

function Intersection(;
        monodromy::Monodromy = equation_by_equation_monodromy(),
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        show_monodromy_progress::Bool = false,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = REGENERATION_ENDGAME,
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = false,
    )
    check_point_tolerances(atol, rtol)
    return Intersection(
        CommonOptions(tracker_options, endgame_options, seed, show_progress),
        monodromy.options, show_monodromy_progress, atol, rtol,
    )
end

reseed(alg::Regeneration, seed::UInt32) = Regeneration(
    with_seed(alg.common, seed), alg.monodromy, alg.show_monodromy_progress,
    alg.sorted, alg.max_codim, alg.atol, alg.rtol,
)

reseed(alg::Intersection, seed::UInt32) = Intersection(
    with_seed(alg.common, seed), alg.monodromy, alg.show_monodromy_progress,
    alg.atol, alg.rtol,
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
    monodromy_options = alg.monodromy
    show_progress = algorithm_show_progress(alg)
    show_monodromy_progress = alg.show_monodromy_progress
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
            intersect_regeneration_phase!(
                out, H, eqs, vars, u, i, codim, F_prev,
                geometry, ℓ, ℓ_coeffs,
                tracker_options, endgame_options, rng, exec, atol, rtol,
            )
            Fᵢ = System(eqs[1:i]; parameters = empty(vars), variables = vars)
            fill_regeneration_phase!(
                out, monodromy_options, eqs, vars, u, i, codim, Fᵢ,
                geometry, ℓ, ℓ_coeffs,
                tracker_options, endgame_options, rng,
                show_monodromy_progress, exec, atol, rtol,
            )
        end
        next_progress!(progress)
    end
    pop!(vars)

    if max_codim >= 0 && max_codim < expected_max_codim
        pop!(out)   # drop the extra codim used to remove spurious points
    end

    filter!(W -> degree(W) > 0, out)
    isempty(out) && return WitnessSet{S}[]

    result = Vector{WitnessSet{S}}(undef, length(out))
    for i in eachindex(out)
        W = out[i]
        P, L = u_transform(W)
        result[i] = WitnessSet(F, L, P; geometry = geometry)
    end
    # Junk removal: a codim-k witness superset can pick up points where its
    # slice crosses a higher-dimensional component; those points lie on that
    # higher-dimensional witness set and are removed here.
    remove_contained_points!(result, rng, exec, atol, rtol)
    filter!(W -> degree(W) > 0, result)
    return result
end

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

# Witness points and linear subspaces are stored in ordered ambient coordinates.
# Equal dimension is therefore insufficient: positional renaming would silently
# reinterpret a witness set built in a different coordinate system.
check_same_ambient_variables(F::System, G::System)::Nothing =
    variables(F) == variables(G) ? nothing : throw(
        ArgumentError(
            "witness sets must use the same ambient variables in the same order.",
        ),
    )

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

solve(
    F::Union{CompositionSystem, FixedParameterSystem}, alg::Regeneration,
    exec::AbstractExecutor = Threaded(),
) = solve(as_system(F), alg, exec)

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
            intersect_with_hypersurface!(Wₖ, Hᵢ, state, atol, rtol)
        end
    end
    return nothing
end

# Points of `W` already contained in `H` stay; the rest are removed from `W` and
# returned, to go up a codimension. The containment test must move H's own witness
# points along `system(H)` and check whether x lies on V(H). Passing the
# accumulated `state.Fᵢ` is wrong: H's points are not on V(Fᵢ), so the move starts
# off-variety and can land spuriously near x (false positive), mis-routing a point
# and dropping a whole component.
function points_off_hypersurface!(
        W::WitnessPoints, H::WitnessSet, state::RegenerationState,
        atol::Float64, rtol::Float64,
    )
    m = .!(
        is_contained(
            W, H, system(H), state.rng, state.geometry, atol, rtol,
            state.tracker_options, state.endgame_options,
        )
    )
    return manage_initial_points!(solutions(W), m)
end

# The largest codimension has no next witness set, so its points off `H` are
# dropped.
function intersect_with_hypersurface!(
        W::WitnessPoints, H::WitnessSet, state::RegenerationState,
        atol::Float64, rtol::Float64,
    )
    points_off_hypersurface!(W, H, state, atol, rtol)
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
    P_next = points_off_hypersurface!(W, H, state, atol, rtol)
    isempty(P_next) && return nothing

    # Track P_next × (d-th roots of unity) through the u-homotopy.
    F₀, G₀, d = u_homotopy_systems(W, F, X, h, vars, u, state.ℓ)
    γ = random_gamma(state.rng)
    roots = ComplexF64[cis(2π * k / d) for k in 0:(d - 1)]
    # One chart for both endpoint systems and every task, so all the tracked
    # representatives are comparable. Empty means the route is affine.
    chart = state.geometry == Geometry.PROJECTIVE ?
        randn(state.rng, ComplexF64, size(F₀)[2]) : ComplexF64[]
    ntasks = wants_tasks(exec) && length(P_next) * d > 1 ? local_ntasks(exec) : 0
    if state.geometry == Geometry.PROJECTIVE
        run_intersection!(
            X, P_next, roots, F₀, G₀, γ, chart, state.ℓ_coeffs, Val(Geometry.PROJECTIVE),
            state.tracker_options, state.endgame_options, ntasks,
        )
    else
        run_intersection!(
            X, P_next, roots, F₀, G₀, γ, chart, state.ℓ_coeffs, Val(Geometry.AFFINE),
            state.tracker_options, state.endgame_options, ntasks,
        )
    end
    return nothing
end

# `ntasks == 0` runs serially. Both branches are concretely typed in the homotopy.
function run_intersection!(
        X::WitnessPoints, P::Vector{Vector{ComplexF64}}, roots::Vector{ComplexF64},
        F₀::S1, G₀::S2, γ::ComplexF64, chart::Vector{ComplexF64},
        ℓ_coeffs::Vector{Float64}, geometry::Val,
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
        ntasks::Int,
    )::Nothing where {S1 <: System, S2 <: System}
    if ntasks > 0
        threaded_intersection!(
            X, P, roots, F₀, G₀, γ, chart, ℓ_coeffs, geometry,
            tracker_options, endgame_options, ntasks,
        )
    else
        eg = endgame_tracker(
            u_homotopy(
                clone_system_evaluator(F₀), clone_system_evaluator(G₀), γ, chart, geometry,
            ),
            tracker_options, endgame_options,
        )
        serial_intersection!(X, P, roots, eg, chart, ℓ_coeffs)
    end
    return nothing
end

function manage_initial_points!(P, m)
    P_next = P[m]
    deleteat!(P, m)
    return P_next
end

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

function serial_intersection!(
        X::WitnessPoints, P, roots, eg::EndgameTracker,
        chart::Vector{ComplexF64}, ℓ_coeffs::Vector{Float64},
    )
    for p in P
        for ζ in roots
            q = track_u_root(eg, u_start_point(p, ζ, chart, ℓ_coeffs))
            isempty(q) || push!(X, q)
        end
    end
    return nothing
end

# Threaded variant: one task per (point, root) pair, each with its own
# u-homotopy built from cloned evaluators (interpreter tapes are mutable, so
# tasks must not share them). All tasks use the same γ, since they track paths
# of the SAME homotopy. Endpoints are collected per job index and pushed in the
# serial order.
function threaded_intersection!(
        X::WitnessPoints, P::Vector{Vector{ComplexF64}}, roots::Vector{ComplexF64},
        F₀::S1, G₀::S2, γ::ComplexF64, chart::Vector{ComplexF64},
        ℓ_coeffs::Vector{Float64}, geometry::Val,
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
        nt::Int,
    )::Nothing where {S1 <: System, S2 <: System}
    nroots = length(roots)
    njobs = length(P) * nroots
    results = [ComplexF64[] for _ in 1:njobs]
    @tasks for k in 1:njobs
        @set ntasks = nt
        @local eg = endgame_tracker(
            u_homotopy(
                clone_system_evaluator(F₀), clone_system_evaluator(G₀),
                γ, chart, geometry,
            ),
            tracker_options, endgame_options,
        )
        i, j = fldmod1(k, nroots)
        q = track_u_root(eg, u_start_point(P[i], roots[j], chart, ℓ_coeffs))
        isempty(q) || (results[k] = q)
    end
    for r in results
        isempty(r) || push!(X, r)
    end
    return nothing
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

# The u-homotopy. Projectively, both sliced endpoint systems are homogeneous and
# one row short of square, and the chart row completes them. The `Val` keeps each
# branch's homotopy type concrete instead of returning a union.
u_homotopy(
    F₀::SystemEvaluator, G₀::SystemEvaluator, γ::ComplexF64,
    ::Vector{ComplexF64}, ::Val{Geometry.AFFINE},
) = StraightLineHomotopy(F₀, G₀; γ = γ)

u_homotopy(
    F₀::SystemEvaluator, G₀::SystemEvaluator, γ::ComplexF64,
    chart::Vector{ComplexF64}, ::Val{Geometry.PROJECTIVE},
) = on_affine_chart(StraightLineHomotopy(F₀, G₀; γ = γ), copy(chart))

# ── Membership within regeneration (structured subspace) ─────────────────────

# Whether each point of X lies on Y's variety. Builds a query subspace reusing
# X's linear equations (plus random rows), passing through each point, then
# moves Y's witness points there and checks proximity.
function is_contained(
        X::WitnessPoints, Y::WitnessSet, F::System, rng::Random.MersenneTwister,
        geometry::Geometry.T, atol::Float64, rtol::Float64,
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
    )::BitVector
    LX = linear_subspace(X)
    LY = linear_subspace(Y)
    (isempty(solutions(Y)) || isempty(solutions(X))) && return falses(length(solutions(X)))

    m, n = size(F)
    cY = codim(LY)
    # Affinely the query rows reuse X's, which keeps `L_x` structured and well
    # conditioned. Projectively they must annihilate `x` instead, so they are
    # drawn fresh per point and projected off it.
    A = geometry == Geometry.PROJECTIVE ? zeros(ComplexF64, 0, 0) : membership_matrix(LX, LY, rng)
    Rs = geometry == Geometry.PROJECTIVE ? [randn(rng, ComplexF64, cY, n) for _ in solutions(X)] :
        Matrix{ComplexF64}[]
    chart = geometry == Geometry.PROJECTIVE ? randn(rng, ComplexF64, n) : ComplexF64[]
    x0 = LA.normalize!(randn(rng, ComplexF64, n))
    y0 = FSVec{ComplexF64}(zeros(ComplexF64, m))
    y = FSVec{ComplexF64}(zeros(ComplexF64, m))
    p_empty = FSVec{ComplexF64}(ComplexF64[])

    # Move Y's witness points with an IntrinsicSubspaceHomotopy, unconditionally
    # (one concrete type, no runtime dispatch). The extrinsic system `[F; A x − b]`
    # is singular at the start points whenever `dim(LY) <= codim(LY)`, so tracks
    # die with PATH_TERMINATED_INVALID_START and a whole component gets dropped.
    # The intrinsic form `x = A(t) v + a(t)` is well conditioned in every
    # dim/codim regime and tracks in only `dim(LY) <= n` coordinates. Projectively
    # the sliced system is square only on a chart, so the chart row joins it.
    ev = clone_system_evaluator(F)
    hom_ev = geometry == Geometry.PROJECTIVE ?
        SystemEvaluator(AffineChartSystem(ev, chart)) : ev
    Hom = IntrinsicSubspaceHomotopy(hom_ev, LY, LY; gamma = random_gamma(rng))
    eg = endgame_tracker(Hom, tracker_options, endgame_options)
    u_buf = FSVec{ComplexF64}(zeros(ComplexF64, size(Hom)[2]))
    amb_buf = FSVec{ComplexF64}(zeros(ComplexF64, n))
    q_chart = zeros(ComplexF64, n)

    out = falses(length(solutions(X)))
    for (idx, x) in enumerate(solutions(X))
        xc = ComplexF64.(x)
        evaluate!(y0, ev, FSVec{ComplexF64}(LA.norm(xc, Inf) .* x0), p_empty)
        evaluate!(y, ev, FSVec{ComplexF64}(xc), p_empty)
        LA.norm(y, Inf) > 1.0e-2 * LA.norm(y0, Inf) && continue

        if geometry == Geometry.PROJECTIVE
            on_chart!(xc, chart)      # compare chart representatives
            Ax = orthonormal_rows_through!(Rs[idx], xc)
            L_x = LinearSubspace(
                ExtrinsicDescription(Ax, zeros(ComplexF64, cY); orthonormal = true),
            )
        else
            L_x = LinearSubspace(
                ExtrinsicDescription(A, A * xc; orthonormal = true),
            )
        end
        set_subspaces!(Hom, LY, L_x)
        rad = max(atol, LA.norm(xc, Inf) * rtol)
        for q0 in solutions(Y)
            q = if geometry == Geometry.PROJECTIVE
                copyto!(q_chart, q0)
                on_chart!(q_chart, chart)
                q_chart
            else
                ComplexF64.(q0)
            end
            intrinsic_coordinates!(u_buf, Hom, q, complex(1.0))
            track!(eg, u_buf)
            pr = PathResult(eg; path_number = 0, start_solution = copy(q))
            is_success(pr) || continue
            ambient_coordinates!(amb_buf, Hom, solution(pr), complex(0.0))
            if vt_distance(InfNorm(), amb_buf, xc) < rad
                out[idx] = true
                break
            end
        end
    end
    return out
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

# ── Fill up witness supersets via monodromy ──────────────────────────────────

# Run monodromy with the overridden options of a `Monodromy`, through
# MonodromySolver + monodromy_solve!.
function monodromy_with_options(
        F::System, X::AbstractVector{<:AbstractVector}, L::LinearSubspace,
        opts::MonodromyOptions, exec::AbstractExecutor, tracker_options::TrackerOptions,
        show_progress::Bool, seed::UInt32,
    )::MonodromyResult
    cp = convert(LinearSubspace{ComplexF64}, L)
    # `monodromy_solve!` seeds its loops from `seed`; the solver's chart takes a
    # tagged stream off the same seed so the two do not share draws.
    return with_monodromy_solver(
        F, cp, opts, tracker_options, SubspaceCoords.AUTO,
        tagged_rng(seed, 0x0000_0001), X,
    ) do MS
        monodromy_solve!(MS, X, cp, seed, show_progress, exec)
    end
end

function fill_up!(
        out, monodromy_options::MonodromyOptions, state::RegenerationState,
        show_monodromy_progress::Bool, exec::AbstractExecutor,
        atol::Float64, rtol::Float64,
    )
    Fᵢ = state.Fᵢ
    for W in out
        if dim(W) > 0 && degree(W) > 0
            opts = regeneration_monodromy_options(monodromy_options, W, atol, rtol)
            res = monodromy_with_options(
                Fᵢ, W.R, linear_subspace(W), opts, exec, state.tracker_options,
                show_monodromy_progress, rand(state.rng, UInt32),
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

# ── Intersecting witness sets (u-homotopy) ───────────────────────────────────

# The u-value `c` such that the appended points `[x; c]` lie on the type-2
# subspace `flag[1][1]`.
get_c(flag) = extrinsic(flag[1][1]).b[1]

"""
    intersect(W::WitnessSet, H::WitnessSet, alg = Intersection(), exec = Threaded())

Intersect the witness set `W` with the witness set `H` of a single hypersurface,
returning the witness sets of `V(system(W)) ∩ V(system(H))` obtained by one
u-regeneration step, one per dimension.

Always a `Vector`, including when the intersection has a single dimension:
unwrapping that case would make the return type depend on the result rather than on
the arguments.

    intersect(W::WitnessSet, f, alg = Intersection(), exec = Threaded())

Compute a witness set `H` for the hypersurface `f` and return `intersect(W, H)`.
"""
function Base.intersect(
        W::WitnessSet,
        H::WitnessSet,
        alg::Intersection = Intersection(),
        exec::AbstractExecutor = Threaded(),
    )
    show_monodromy_progress = alg.show_monodromy_progress
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
    monodromy_options = alg.monodromy
    atol = alg.atol
    rtol = alg.rtol
    rng = Random.MersenneTwister(algorithm_seed(alg))
    size(system(H))[1] == 1 ||
        throw(ArgumentError("The second argument must be defined by a single equation."))
    size(system(W))[2] == size(system(H))[2] ||
        throw(ArgumentError("Witness sets must be in the same ambient space."))
    check_same_ambient_variables(system(W), system(H))
    check_regeneration_input(system(W), "`intersect`")
    check_regeneration_input(system(H), "`intersect`")

    vars = collect(variables(system(W)))
    u = fresh_variable(vars)
    vars_u = [vars; u]
    # Both inputs must agree: a projective step keeps the whole flag linear, and
    # mixing the two would slice one of the varieties in the wrong ambient space.
    W.geometry == H.geometry || throw(
        ArgumentError(
            "cannot intersect a projective witness set with an affine one; both " *
                "must be projective or both affine.",
        ),
    )
    geometry = W.geometry

    # The ambient-variable guard above makes positional renaming unnecessary.
    eqs = regeneration_equations(system(W))
    heqs = regeneration_equations(system(H))
    h = heqs[1]
    ℓ_coeffs = geometry == Geometry.PROJECTIVE ? randn(rng, length(vars)) : Float64[]
    ℓ = linear_form([eqs; h], vars, ℓ_coeffs)

    # Flags in (n+1)-space; the u-value fixes the appended coordinate.
    flagW = get_flag(1:2, linear_subspace(W), rng)
    flagH = get_flag(1:1, linear_subspace(H), rng)
    cW = get_c(flagW)
    cH = get_c(flagH)

    W₁ = WitnessPoints(
        flagW[1][1], flagW[1][2], [ComplexF64[x; cW] for x in solutions(W)],
    )
    # A point set `W` has no next codimension to regenerate into.
    Ws = WitnessPoints[W₁]
    dim(W) == 0 ||
        push!(Ws, WitnessPoints(flagW[2][1], flagW[2][2], Vector{Vector{ComplexF64}}()))
    Hᵤ = WitnessSet(
        System(heqs; parameters = empty(vars_u), variables = vars_u), flagH[1][1],
        [ComplexF64[x; cH] for x in solutions(H)],
    )

    intersect_state = RegenerationState(
        [eqs; h], vars_u, u, length(eqs) + 1, 2,
        System(eqs; parameters = empty(vars_u), variables = vars_u),
        geometry, ℓ, ℓ_coeffs,
        tracker_options, endgame_options, rng,
    )

    if length(Ws) == 2
        intersect_with_hypersurface!(W₁, Hᵤ, Ws[2], intersect_state, exec, atol, rtol)
    else
        intersect_with_hypersurface!(W₁, Hᵤ, intersect_state, atol, rtol)
    end
    fill_state = RegenerationState(
        [eqs; h], vars_u, u, length(eqs) + 1, 2,
        System([eqs; h]; parameters = empty(vars_u), variables = vars_u),
        geometry, ℓ, ℓ_coeffs,
        tracker_options, endgame_options, rng,
    )
    # The d-th-root tracking can reach the same solution more than once; dedupe
    # the start points so the monodromy fill-up is not seeded with duplicates.
    for Wi in Ws
        isempty(Wi.R) || (Wi.R = unique_points(Wi.R; atol = atol, rtol = rtol))
    end
    fill_up!(
        Ws, monodromy_options, fill_state, show_monodromy_progress, exec, atol, rtol,
    )

    G = System([eqs; h]; parameters = empty(vars), variables = vars)
    out = WitnessSet{typeof(G)}[]
    for Wi in Ws
        P, L = u_transform(Wi)
        push!(out, WitnessSet(G, L, P; geometry = geometry))
    end
    # Remove spurious witness points of a lower-dimensional set that actually
    # lie on a higher-dimensional component (they are junk from the u-homotopy).
    remove_contained_points!(out, rng, exec, atol, rtol)
    filter!(X -> degree(X) > 0, out)
    return out
end

# For witness sets sorted by decreasing dimension, drop from each set the points
# that are contained in any higher-dimensional set (junk points).
function remove_contained_points!(
        out::Vector{<:WitnessSet}, rng::Random.MersenneTwister,
        exec::AbstractExecutor, atol::Float64, rtol::Float64,
    )
    stable_sort!(out, dim_greater)
    for i in eachindex(out)
        Wi = out[i]
        isempty(Wi.R) && continue
        keep = trues(length(Wi.R))
        for j in 1:(i - 1)
            dim(out[j]) > dim(Wi) || continue
            for (idx, p) in enumerate(Wi.R)
                keep[idx] || continue
                membership(
                    p, out[j],
                    Membership(;
                        atol, rtol, show_progress = false, seed = rand(rng, UInt32),
                    ),
                    exec,
                ) && (keep[idx] = false)
            end
        end
        out[i] = WitnessSet(
            Wi.F, Wi.L, Wi.R[keep]; geometry = Wi.geometry,
        )
    end
    return nothing
end

Base.intersect(
    W::WitnessSet, f::MP.AbstractPolynomialLike, alg::Intersection = Intersection(),
    exec::AbstractExecutor = Threaded(),
) = intersect(W, Expression(f), alg, exec)

function Base.intersect(
        W::WitnessSet,
        f::Expression,
        alg::Intersection = Intersection(),
        exec::AbstractExecutor = Threaded(),
    )
    rng = Random.MersenneTwister(algorithm_seed(alg))
    H = hypersurface_witness_set(
        f, as_variables(collect(variables(system(W)))), rng, alg, exec, W.geometry,
    )
    return intersect(W, H, reseed(alg, rand(rng, UInt32)), exec)
end

# Witness set of `V(f)` in the ambient space of `vars`, which may hold variables
# `f` does not use. The slice matches the flag the regeneration step builds: an
# affine line, or a linear plane when the step runs projectively.
hypersurface_witness(alg::Intersection, seed::UInt32)::Witness{TotalDegree} =
    Witness(
    with_seed(alg.common, seed), -1, -1,
    TotalDegree(;
        tracker_options = algorithm_tracker_options(alg),
        endgame_options = algorithm_endgame_options(alg),
        seed = seed, show_progress = algorithm_show_progress(alg),
    ),
)

hypersurface_slice(rng::Random.MersenneTwister, n::Int, geometry::Geometry.T) =
    geometry == Geometry.PROJECTIVE ? rand_subspace(rng, n; dim = 2, linear = true) :
    rand_subspace(rng, n; dim = 1)

# A rational `f` is solved through its numerator, with its poles dropped.
function hypersurface_witness_set(
        f::Expression, vars::Vector{Expression}, rng::Random.MersenneTwister,
        alg::Intersection, exec::AbstractExecutor, geometry::Geometry.T,
    )::WitnessSet
    extra = variables(f; parameters = vars)
    isempty(extra) || throw(
        ArgumentError(
            "the hypersurface must be given in the variables of the witness set, " *
                "but `$(f)` also uses $(join(extra, ", ")).",
        ),
    )
    (p, q) = num_den(f)
    !(is_polynomial(p, vars) && is_polynomial(q, vars)) && throw(
        ArgumentError(
            "`intersect` needs a hypersurface that is polynomial or rational in " *
                "the variables, but `$(f)` is neither.",
        ),
    )
    h = System([f]; parameters = Expression[], variables = vars)
    return with_numerator_system(f, h, vars) do G, Q
        Wp = solve(
            G, hypersurface_slice(rng, length(vars), geometry),
            hypersurface_witness(alg, rand(rng, UInt32)), exec,
        )
        R = drop_poles(Q, solutions(Wp))
        WitnessSet(h, linear_subspace(Wp), R; geometry = geometry)
    end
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
