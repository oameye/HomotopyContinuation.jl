# A tighter singular-accuracy threshold than `REGENERATION_ENDGAME`, so points on
# higher-dimensional components are rejected as singular.
const DECOMPOSITION_ENDGAME = EndgameOptions(;
    max_endgame_steps = 100, max_endgame_extended_steps = 100, singular_accuracy = 1.0e-10,
)

decompose_stage_monodromy() = Monodromy(;
    trace_test_tol = 1.0e-10, parameter_sampler = weighted_normal,
    show_progress = false, warning = false,
)

decomposition_regeneration() = Regeneration(; endgame_options = DECOMPOSITION_ENDGAME)

"""
    Decomposition(regeneration; monodromy, max_iters, warning, atol, rtol, seed)
    Decomposition(; options...)

Compute the numerical irreducible decomposition of a variety: run the
equation-by-equation stage `regeneration` to obtain witness supersets, then split
each into irreducible components. The [`undecided_points`](@ref) of a witness
superset are not split: each set of them is returned as one unresolved witness
set, counted by [`unresolved_degree`](@ref). The superset's
[`undecided_queries`](@ref) and [`nlost_paths`](@ref) are carried by the
result, and the outcome of its trace test by [`return_code`](@ref).

Applied to a [`WitnessSet`](@ref) it runs only the splitting stage.

The default `regeneration` is [`Regeneration`](@ref) with its own defaults except
`endgame_options = EndgameOptions(; max_endgame_steps = 100,
max_endgame_extended_steps = 100, singular_accuracy = 1e-10)`, which reject points
on a higher-dimensional component as singular. A `regeneration` carries its own
options; the keywords below configure the splitting stage alone.

## Options

* `monodromy = Monodromy(; trace_test_tol = 1e-10, parameter_sampler =
  weighted_normal, show_progress = false, warning = false)`: the
  [`Monodromy`](@ref) that runs the splitting stage. Its loops track with its
  `tracker_options` in its `coords`, and its `show_progress`, `catch_interrupt`
  and `warning` apply to every monodromy run. This algorithm fixes its
  `permutations`, `trace_test`, `single_loop_per_start_solution`,
  `equivalence_classes`, `unique_points_atol` and `unique_points_rtol`: the
  splitting runs trace-tested single loops that record permutations and identifies
  points by `atol` and `rtol`. As for every nested algorithm, its `seed` is
  replaced by seeds drawn from this algorithm's `seed`. The two stages use
  different trace-test tolerances, hence the separate `monodromy`.
* `max_iters = 50`: iterations of the splitting stage per witness superset.
  Non-negative.
* `warning = true`: warn when a trace test fails or does not run, and when the
  splitting stops at `max_iters` with witness points unresolved.
* `atol = 1e-14`, `rtol = sqrt(eps())`: two points closer than
  `max(atol, rtol * ‖x‖∞)` in the infinity norm are the same point. Non-negative.
* `seed`: the `UInt32` both stages descend from; the `seed` of `regeneration` and
  of `monodromy` is replaced by one drawn from it. Random by default.
"""
struct Decomposition{R <: Regeneration, M <: Monodromy} <: AbstractAlgorithm
    seed::UInt32
    regeneration::R
    monodromy::M
    max_iters::Int
    warning::Bool
    atol::Float64
    rtol::Float64
end

function Decomposition(
        regeneration::Regeneration = decomposition_regeneration();
        monodromy::Monodromy = decompose_stage_monodromy(),
        max_iters::Int = 50,
        warning::Bool = true,
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
    )
    check_option(max_iters >= 0, :max_iters, max_iters, "non-negative")
    check_point_tolerances(atol, rtol)
    return Decomposition(
        seed, regeneration, monodromy, max_iters, warning, atol, rtol,
    )
end

algorithm_seed(alg::Decomposition)::UInt32 = alg.seed
seed(alg::Decomposition)::UInt32 = alg.seed

reseed(alg::Decomposition, seed::UInt32) = Decomposition(
    seed, alg.regeneration, alg.monodromy, alg.max_iters, alg.warning, alg.atol,
    alg.rtol,
)

function decompose(
        Ws::Vector{WT},
        alg::Decomposition,
        exec::AbstractExecutor,
        seed::UInt32,
    )::NumericalIrreducibleDecomposition{WT} where {WT <: WitnessSet}
    monodromy = alg.monodromy
    max_iters = alg.max_iters
    warning = alg.warning
    atol = alg.atol
    rtol = alg.rtol
    rng = Random.MersenneTwister(algorithm_seed(alg))

    Ws = stable_sort!(copy(Ws), dim_greater)
    options = decompose_monodromy_options(monodromy.options, atol, rtol)
    out = WT[]
    codes = Dict{Int, DecompositionCode.T}()

    for witness in Ws
        if degree(witness) > 0
            dec, code = decompose_with_monodromy(
                witness, monodromy, options, max_iters, warning, rng, exec,
                atol, rtol,
            )
            append!(out, dec)
            codes[dim(witness)] = max(code, get(codes, dim(witness), code))
        end
        isempty(witness.undecided) || push!(
            out,
            WitnessSet(
                witness.F, witness.L, copy(witness.undecided);
                geometry = witness.geometry, irreducibility = Irreducibility.UNKNOWN,
            ),
        )
    end
    return NumericalIrreducibleDecomposition(
        out, codes, sum(undecided_queries, Ws; init = 0), sum(nlost_paths, Ws; init = 0),
        seed,
    )
end

solve(
    F::Union{CompositionSystem, FixedParameterSystem}, alg::Decomposition,
    exec::AbstractExecutor = Threaded(),
) = solve(as_system(F), alg, exec)

# Every loop and the union-find share one notion of point identity: the solver's
# distance, never a symmetry quotient.
struct DecompositionPointIdentity{UP <: UniquePoints}
    unique_points::UP
    master::Vector{Vector{ComplexF64}}
    parent::Vector{Int}
    done::BitVector
end

function DecompositionPointIdentity(MS::MonodromySolver, n::Int)
    solver_points = MS.unique_points
    identity_points = UniquePoints(
        n;
        distance = solver_points.tree.distance,
        group_actions = solver_points.group_actions,
        triangle_inequality = solver_points.tree.triangle_inequality,
    )
    return DecompositionPointIdentity(
        identity_points, Vector{Vector{ComplexF64}}(), Int[], BitVector(),
    )
end

function identity_root!(identity::DecompositionPointIdentity, i::Int)::Int
    parent = identity.parent
    root = i
    while parent[root] != root
        root = parent[root]
    end
    while parent[i] != root
        parent[i], i = root, parent[i]
    end
    return root
end

function union_identities!(
        identity::DecompositionPointIdentity, a::Int, b::Int,
    )::Nothing
    root_a = identity_root!(identity, a)
    root_b = identity_root!(identity, b)
    root_a != root_b && (identity.parent[root_a] = root_b)
    return nothing
end

function point_identity!(
        identity::DecompositionPointIdentity,
        point::Vector{ComplexF64},
        atol::Float64,
        rtol::Float64,
    )::Int
    candidate = length(identity.master) + 1
    id, is_new = add_point!(
        identity.unique_points, point, candidate;
        atol = atol, rtol = rtol,
    )
    if is_new
        push!(identity.master, point)
        push!(identity.parent, candidate)
        push!(identity.done, false)
    end
    return id
end

function point_identity!(
        identity::DecompositionPointIdentity,
        path_result::PathResult,
        atol::Float64,
        rtol::Float64,
    )::Int
    return point_identity!(identity, solution(path_result), atol, rtol)
end

function absorb_monodromy_result!(
        identity::DecompositionPointIdentity,
        result::MonodromyResult,
        atol::Float64,
        rtol::Float64,
    )::Nothing
    path_results = results(result)
    indices = Int[point_identity!(identity, r, atol, rtol) for r in path_results]
    Π = permutations(result)
    for column in eachcol(Π), (i, j) in enumerate(column)
        (j == 0 || i > length(indices) || j > length(indices)) && continue
        union_identities!(identity, indices[i], indices[j])
    end
    return nothing
end

# `Inf` unless the test ran over every path of the loop, so missing evidence fails a
# gate that accepts on a small value.
function trace_gate(res::MonodromyResult)::Float64
    has_trace_test(res) || return Inf
    return trace_residual(res)
end

# With `single_loop_per_start_solution = true`, newly found points are never queued
# onto the trace loop, so `has_trace_test(res)` turns false even with zero dropped
# paths; finding a point outside the input set already proves it incomplete.
function discovered_new_points(res::MonodromyResult)::Bool
    counts = res.statistics.solutions
    return !isempty(counts) && nresults(res) > first(counts)
end

function decompose_with_monodromy(
        W::WT, monodromy::Monodromy, options::MonodromyOptions, max_iters::Int,
        warning::Bool, rng::Random.MersenneTwister, exec::AbstractExecutor,
        atol::Float64, rtol::Float64,
    )::Tuple{Vector{WT}, DecompositionCode.T} where {WT <: WitnessSet}
    P = solutions(W)
    L = linear_subspace(W)
    G = system(W)
    n = ambient_dim(L)
    decomposition = WT[]

    if dim(L) >= n
        for p in P
            push!(decomposition, WitnessSet(G, L, [p]; irreducibility = Irreducibility.IRREDUCIBLE))
        end
        return decomposition, DecompositionCode.TRACE_TEST_PASSED
    end

    cp = convert(LinearSubspace{ComplexF64}, L)
    return with_monodromy_solver(
        G, cp, options, algorithm_tracker_options(monodromy), monodromy.coords, rng, P,
    ) do MS
        decompose_with_solver(
            MS, decomposition, G, L, cp, P, n, monodromy, options, max_iters, warning,
            rng, exec, atol, rtol,
        )
    end
end

function decompose_with_solver(
        MS::MonodromySolver, decomposition::Vector{WT}, G, L, cp, P, n::Int,
        monodromy::Monodromy, options::MonodromyOptions, max_iters::Int,
        warning::Bool, rng::Random.MersenneTwister, exec::AbstractExecutor,
        atol::Float64, rtol::Float64,
    )::Tuple{Vector{WT}, DecompositionCode.T} where {WT <: WitnessSet}
    res = monodromy_solve!(MS, P, cp, monodromy, rand(rng, UInt32), exec)
    discovered = discovered_new_points(res)
    code = if trace_gate(res) <= options.trace_test_tol
        DecompositionCode.TRACE_TEST_PASSED
    elseif has_trace_test(res) || discovered
        DecompositionCode.TRACE_TEST_FAILED
    else
        DecompositionCode.TRACE_TEST_INCONCLUSIVE
    end

    if warning && code != DecompositionCode.TRACE_TEST_PASSED
        if has_trace_test(res)
            @warn "Trying to decompose a non-complete set of witness points for " *
                "codimension $(dim(L)) (trace test failed). Output contains all " *
                "components for which the trace test succeeded."
        elseif discovered
            found = nresults(res) - first(res.statistics.solutions)
            @warn "Trying to decompose a non-complete set of witness points for " *
                "codimension $(dim(L)) (monodromy found $found missing witness " *
                "point(s)). Output contains all components for which the trace " *
                "test succeeded."
        elseif MS.trace_paths == 0
            @warn "The trace test for codimension $(dim(L)) did not run: no path " *
                "reached the halfway subspace, so there is no trace to compare " *
                "against. Output contains all components for which the trace test " *
                "succeeded."
        else
            @warn "The trace test for codimension $(dim(L)) is inconclusive: " *
                "the trace sums $(MS.trace_paths) of $(nresults(res)) points " *
                "($(MS.trace_dropped) paths failed around the trace loop), fewer " *
                "than the witness set holds. Output contains all " *
                "components for which the trace test succeeded."
        end
    end

    # One loop fragments a component into partial orbits and `monodromy_solve!`
    # shifts indices, so orbits are merged by point identity across iterations.
    identity = DecompositionPointIdentity(MS, n)
    absorb_monodromy_result!(identity, res, atol, rtol)
    master = identity.master
    done = identity.done
    running_degree = length(master)

    iter = 0
    inconclusive = 0
    while any(!, done)
        iter += 1
        iter > max_iters && break

        # Each call needs a fresh seed off `rng`; reusing one rebuilds the
        # identical loops and the iteration never converges.
        if iter > 1
            active = [master[k] for k in eachindex(master) if !done[k]]
            n_before = length(master)
            res = monodromy_solve!(
                MS, active, cp, monodromy, rand(rng, UInt32), exec,
            )
            absorb_monodromy_result!(identity, res, atol, rtol)
            running_degree += length(master) - n_before
        end

        orbit_of = Dict{Int, Vector{Int}}()
        for k in eachindex(master)
            done[k] && continue
            push!(get!(orbit_of, identity_root!(identity, k), Int[]), k)
        end

        for orbit in values(orbit_of)
            # An earlier orbit in this pass may already have certified these points.
            live_orbit = [k for k in orbit if !done[k]]
            isempty(live_orbit) && continue

            P_orbit = master[live_orbit]
            n_before = length(master)
            res_orbit = monodromy_solve!(
                MS, P_orbit, cp, monodromy, rand(rng, UInt32), exec,
            )

            # The trace-test run may discover points and connections; fold them in first.
            absorb_monodromy_result!(identity, res_orbit, atol, rtol)
            running_degree += length(master) - n_before
            root = identity_root!(identity, first(live_orbit))
            grown_orbit = [
                k for k in eachindex(master)
                    if !done[k] && identity_root!(identity, k) == root
            ]

            if trace_gate(res_orbit) >= options.trace_test_tol
                (has_trace_test(res_orbit) || discovered_new_points(res_orbit)) ||
                    (inconclusive += 1)
                continue
            end

            # Singleton gate: a point of a degree > 1 component often passes the
            # trace test alone before accumulation connects it to its siblings.
            (length(grown_orbit) > 1 || iter >= 5) || continue

            push!(
                decomposition,
                WitnessSet(
                    G, L, copy(master[grown_orbit]);
                    irreducibility = Irreducibility.IRREDUCIBLE,
                ),
            )
            for k in grown_orbit
                done[k] = true
            end
        end
        if sum(degree, decomposition; init = 0) == running_degree
            break
        end
    end

    unresolved = Dict{Int, Vector{Int}}()
    for k in eachindex(master)
        done[k] && continue
        push!(get!(unresolved, identity_root!(identity, k), Int[]), k)
    end
    unresolved_degree = sum(length, values(unresolved); init = 0)
    for orbit in values(unresolved)
        push!(
            decomposition,
            WitnessSet(
                G, L, copy(master[orbit]); irreducibility = Irreducibility.UNKNOWN,
            ),
        )
    end

    if warning && unresolved_degree > 0
        detail = inconclusive > 0 ?
            "; $inconclusive orbit trace test(s) were inconclusive because paths failed to track" :
            ""
        @warn "Decomposition stopped after $max_iters iteration(s) with " *
            "$unresolved_degree of $running_degree witness point(s) still unresolved$detail. " *
            "They are returned with irreducibility UNKNOWN."
    end

    return decomposition, code
end

decompose_monodromy_options(
    M::MonodromyOptions, atol::Float64, rtol::Float64,
) = with_fields(
    M,
    (
        permutations = true, trace_test = true,
        single_loop_per_start_solution = true,
        # Decomposition owns point identity: its tolerances, no symmetry quotient.
        unique_points_atol = atol,
        endpoint_rtol = false,
        unique_points_rtol = rtol,
        equivalence_classes = false,
    ),
)

"""
    DecompositionCode.TRACE_TEST_PASSED
    DecompositionCode.TRACE_TEST_INCONCLUSIVE
    DecompositionCode.TRACE_TEST_FAILED

The outcome of the trace test [`Decomposition`](@ref) runs on a witness superset
before splitting it, read with [`return_code`](@ref). `TRACE_TEST_PASSED` when it
passed, so no component found is missing witness points; `TRACE_TEST_FAILED`
when it ran and failed, or the trace loop discovered missing witness points, so
components miss witness points; `TRACE_TEST_INCONCLUSIVE` when paths failed
around the trace loop, so it could not decide. The components found are returned
in every case.
"""
@enumx DecompositionCode::Int8 begin
    TRACE_TEST_PASSED
    TRACE_TEST_INCONCLUSIVE
    TRACE_TEST_FAILED
end

"""
    NumericalIrreducibleDecomposition

Stores the irreducible components of `V(F)` as witness sets grouped by
dimension. Construct with [`Decomposition`](@ref).
"""
struct NumericalIrreducibleDecomposition{W <: WitnessSet} <: AbstractResult
    Witness_Sets::Dict{Int, Vector{W}}
    codes::Dict{Int, DecompositionCode.T}
    undecided_queries::Int
    lost_paths::Int
    seed::UInt32
end

function NumericalIrreducibleDecomposition(
        Ws::Vector{WT}, codes::Dict{Int, DecompositionCode.T}, undecided_queries::Int,
        lost_paths::Int, seed::UInt32,
    ) where {WT <: WitnessSet}
    D = Dict{Int, Vector{WT}}()
    for witness in Ws
        push!(get!(D, dim(witness), WT[]), witness)
    end
    return NumericalIrreducibleDecomposition(D, codes, undecided_queries, lost_paths, seed)
end

witness_dims(N::NumericalIrreducibleDecomposition) = collect(Int, keys(N.Witness_Sets))

function select_witness_sets(
        keep::K, N::NumericalIrreducibleDecomposition, dims::Vector{Int},
    ) where {K}
    D = N.Witness_Sets
    out = empty(D)
    for k in dims
        haskey(D, k) || continue
        Ws = filter(W -> keep(W.irreducibility), D[k])
        isempty(Ws) || (out[k] = Ws)
    end
    return out
end

"""
    witness_sets(N::NumericalIrreducibleDecomposition; dims)

Return the witness sets stored in `N` as a `Dict` keyed by dimension, restricted
to the dimensions in `dims`, by default every dimension present in `N`; an empty
`dims` selects nothing. Unresolved witness sets are included, so incomplete
numerical work is never hidden: [`irreducible_components`](@ref) and
[`unresolved_witness_sets`](@ref) select by [`Irreducibility`](@ref).
"""
witness_sets(N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N)) =
    select_witness_sets(Returns(true), N, dims)

seed(N::NumericalIrreducibleDecomposition) = N.seed

"""
    irreducible_components(N::NumericalIrreducibleDecomposition; dims)

The witness sets of `N` in the dimensions `dims` proven irreducible by the
decomposition trace tests, keyed by dimension.
"""
irreducible_components(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
) = select_witness_sets(==(Irreducibility.IRREDUCIBLE), N, dims)

"""
    unresolved_witness_sets(N::NumericalIrreducibleDecomposition; dims)

The witness sets of `N` in the dimensions `dims` whose irreducibility has not
been decided, keyed by dimension.
"""
unresolved_witness_sets(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
) = select_witness_sets(==(Irreducibility.UNKNOWN), N, dims)

"""
    unresolved_degree(N::NumericalIrreducibleDecomposition; dims) -> Int

The total degree of the witness sets in the dimensions `dims` whose
irreducibility is still unresolved.
"""
function unresolved_degree(
        N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
    )::Int
    D = unresolved_witness_sets(N; dims = dims)
    return sum((degree(W) for Ws in values(D) for W in Ws); init = 0)
end

"""
    ncomponents(N::NumericalIrreducibleDecomposition; dims)

Return the number of *proven irreducible* components in the dimensions `dims`,
by default every dimension present in `N`. Unresolved witness sets are available
through [`unresolved_witness_sets`](@ref) and are not counted as components until
the trace test proves irreducibility.
"""
function ncomponents(
        N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
    )::Int
    D = irreducible_components(N; dims = dims)
    return sum(length, values(D); init = 0)
end

"""
    degrees(N::NumericalIrreducibleDecomposition; dims)

Return a `Dict` mapping each dimension in `dims`, by default every dimension
present in `N`, to the degrees of its proven irreducible components. Unresolved
witness degree is reported separately by [`unresolved_degree`](@ref).
"""
function degrees(
        N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
    )
    D = irreducible_components(N; dims = dims)
    return Dict(k => [degree(W) for W in Ws] for (k, Ws) in D)
end

"""
    undecided_queries(N::NumericalIrreducibleDecomposition) -> Int

The [`undecided_queries`](@ref) of the witness supersets `N` was split from:
points the equation-by-equation stage could not test against a hypersurface. A
positive count means a component may be missing points.
"""
undecided_queries(N::NumericalIrreducibleDecomposition)::Int = N.undecided_queries

"""
    nlost_paths(N::NumericalIrreducibleDecomposition) -> Int

The [`nlost_paths`](@ref) of the witness supersets `N` was split from. A positive
count means a component may be missing points, or missing altogether.
"""
nlost_paths(N::NumericalIrreducibleDecomposition)::Int = N.lost_paths

"""
    return_code(N::NumericalIrreducibleDecomposition; dims) -> DecompositionCode.T

The worst [`DecompositionCode`](@ref) of the superset trace tests in the
dimensions `dims`, by default every decomposed dimension: `TRACE_TEST_FAILED`
over `TRACE_TEST_INCONCLUSIVE` over `TRACE_TEST_PASSED`. A dimension whose superset had no
witness points ran no test and does not count.
"""
function return_code(
        N::NumericalIrreducibleDecomposition;
        dims::Vector{Int} = collect(Int, keys(N.codes)),
    )::DecompositionCode.T
    code = DecompositionCode.TRACE_TEST_PASSED
    for k in dims
        haskey(N.codes, k) && (code = max(code, N.codes[k]))
    end
    return code
end

function max_dim(N::NumericalIrreducibleDecomposition)::Int
    ks = keys(irreducible_components(N))
    return isempty(ks) ? -1 : maximum(ks)
end

function Base.show(io::IO, N::NumericalIrreducibleDecomposition)
    D = irreducible_components(N)
    U = unresolved_witness_sets(N)
    total = sum(length, values(D); init = 0)
    unresolved_sets = sum(length, values(U); init = 0)
    unresolved_deg = unresolved_degree(N)
    s = total == 1 ? "component" : "components"
    header = "Numerical irreducible decomposition with $total proven $s"
    println(io, header)
    println(io, "="^length(header))
    if unresolved_sets > 0
        println(io, "• $unresolved_sets unresolved witness set(s), total degree $unresolved_deg.")
    end
    q = undecided_queries(N)
    q > 0 && println(io, "• $q undecided hypersurface membership quer$(q == 1 ? "y" : "ies"): components may be missing points.")
    l = nlost_paths(N)
    l > 0 && println(io, "• $l lost path(s): components may be missing points.")
    for d in stable_sort!(collect(Int, keys(N.codes)), isgreater_than)
        N.codes[d] == DecompositionCode.TRACE_TEST_PASSED ||
            println(io, "• dimension $d: $(N.codes[d]), components may be missing points.")
    end
    mdim = max_dim(N)
    if mdim >= 0
        for d in mdim:-1:0
            if haskey(D, d)
                n = length(D[d])
                n > 0 && println(io, "• $n proven component(s) of dimension $d.")
            end
        end
        println(io, "\n degree table of proven components:")
        degree_table(io, N)
    end
    return
end

function degree_table(io::IO, N::NumericalIrreducibleDecomposition)
    D = irreducible_components(N)
    ks = stable_sort!(collect(Int, keys(D)), isgreater_than)

    rows = Vector{Tuple{String, String}}()
    for k in ks
        comps = stable_sort!(Int[degree(W) for W in D[k]], isgreater_than)
        deg_str = if length(comps) == 1
            string(first(comps))
        elseif length(comps) <= 10
            string("(", join(comps, ", "), ")")
        else
            string("(", join(comps[1:10], ", "), ", ...)")
        end
        push!(rows, (string(k), deg_str))
    end

    h1, h2 = "dimension", "degrees of components"
    w1 = maximum(length, [h1; [r[1] for r in rows]])
    w2 = maximum(length, [h2; [r[2] for r in rows]])

    center(s, w) = begin
        pad = w - length(s)
        l = pad ÷ 2
        string(" "^l, s, " "^(pad - l))
    end
    top = string("╭─", "─"^w1, "─┬─", "─"^w2, "─╮")
    mid = string("├─", "─"^w1, "─┼─", "─"^w2, "─┤")
    bot = string("╰─", "─"^w1, "─┴─", "─"^w2, "─╯")

    println(io, top)
    println(io, "│ ", center(h1, w1), " │ ", center(h2, w2), " │")
    println(io, mid)
    for (a, b) in rows
        println(io, "│ ", center(a, w1), " │ ", center(b, w2), " │")
    end
    print(io, bot)
    return
end

"""
    solve(W::WitnessSet, alg::Decomposition = Decomposition(), exec = Threaded())
    solve(Ws::Vector{<:WitnessSet}, alg::Decomposition, exec = Threaded())

Decompose a witness set, or the witness supersets [`Regeneration`](@ref) returns,
into irreducible components, returned as a
[`NumericalIrreducibleDecomposition`](@ref) as `solve(F, Decomposition())` does.
See [`Decomposition`](@ref) for the options.
"""
function solve(
        Ws::Vector{WT}, alg::Decomposition, exec::AbstractExecutor = Threaded(),
    )::NumericalIrreducibleDecomposition{WT} where {WT <: WitnessSet}
    return decompose(Ws, alg, exec, algorithm_seed(alg))
end

solve(
    W::WitnessSet, alg::Decomposition = Decomposition(),
    exec::AbstractExecutor = Threaded(),
) = solve([W], alg, exec)

"""
    solve(F, alg::Decomposition, exec = Threaded())

Compute the numerical irreducible decomposition of `V(F)`, returned as a
[`NumericalIrreducibleDecomposition`](@ref): run the [`Regeneration`](@ref) stage
to obtain witness supersets, then split each into irreducible components.

`F` may be a [`System`](@ref), a [`CompositionSystem`](@ref) or a
[`FixedParameterSystem`](@ref). See
[`Decomposition`](@ref) for the options. Both stages draw from `seed`, so the same
`seed` gives the same decomposition regardless of the state of the global random
number generator.
"""
function solve(
        F::S,
        alg::Decomposition,
        exec::AbstractExecutor = Threaded(),
    )::NumericalIrreducibleDecomposition{WitnessSet{S}} where {S <: System}
    seed = algorithm_seed(alg)
    rng = Random.MersenneTwister(seed)

    Ws = solve(F, reseed(alg.regeneration, rand(rng, UInt32)), exec)
    return decompose(Ws, reseed(alg, rand(rng, UInt32)), exec, seed)
end
