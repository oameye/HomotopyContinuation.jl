## Intersection of a witness set with a hypersurface by one regeneration step.

"""
    Intersection(; monodromy, atol, rtol, options...)

Intersect a [`WitnessSet`](@ref) with another witness set or with a hypersurface,
by one regeneration step followed by a monodromy fill-up.

## Options

* `monodromy`, `atol`, `rtol`: as for [`Regeneration`](@ref), with the same
  defaults; the `Monodromy` runs the fill-up.
* `options...`: the [`CommonOptions`](@ref) keywords of the regeneration step,
  with the default
  `endgame_options` of [`Regeneration`](@ref) and `show_progress = false`. One
  regeneration step renders no bar of its own: `show_progress` applies to the
  witness set computed for a hypersurface argument.
"""
struct Intersection{M <: Monodromy} <: AbstractAlgorithm
    common::CommonOptions
    monodromy::M
    atol::Float64
    rtol::Float64
end

function Intersection(;
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        tracker_options::TrackerOptions = TrackerOptions(),
        monodromy::Monodromy = equation_by_equation_monodromy(tracker_options),
        endgame_options::EndgameOptions = REGENERATION_ENDGAME,
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = false,
    )
    check_point_tolerances(atol, rtol)
    return Intersection(
        CommonOptions(tracker_options, endgame_options, seed, show_progress),
        monodromy, atol, rtol,
    )
end

reseed(alg::Intersection, seed::UInt32) = Intersection(
    with_seed(alg.common, seed), alg.monodromy, alg.atol, alg.rtol,
)

# Witness points and linear subspaces are stored in ordered ambient coordinates.
# Equal dimension is therefore insufficient: positional renaming would silently
# reinterpret a witness set built in a different coordinate system.
check_same_ambient_variables(F::System, G::System)::Nothing =
    variables(F) == variables(G) ? nothing : throw(
        ArgumentError(
            "witness sets must use the same ambient variables in the same order.",
        ),
    )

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
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
    monodromy = alg.monodromy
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
        intersect_with_hypersurface!(W₁, Hᵤ, intersect_state, exec, atol, rtol)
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
    fill_up!(Ws, monodromy, fill_state, exec, atol, rtol)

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
