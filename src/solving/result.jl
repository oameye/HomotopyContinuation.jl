## Result — aggregate result from solve().

# ---------------------------------------------------------------------------
# Solution clustering — group successful paths converging to the same endpoint
# ---------------------------------------------------------------------------

"""
    cluster_solutions(path_results, atol, rtol, group_actions) -> (clusters, multiplicity)

Group successful path results by solution proximity. Returns:
- `clusters::Vector{Vector{Int}}` — groups of indices into `path_results`
- `multiplicity::Vector{Int}` — per-path multiplicity (group size, 0 for non-success)

Two solutions are considered identical if their infinity-norm distance is
≤ `max(atol, rtol * max(norm(s1), norm(s2)))`. Uses union-find to compute
connected components over the tolerance graph, so the result is transitive
and order-independent: if A≈B and B≈C then A, B, C are always in one cluster.

Only endpoints the endgame flagged singular are eligible to merge. Two regular
roots resolved to machine precision are distinct solutions however close they
lie, and `rtol` is far coarser than that resolution; merging them would drop
roots and relabel the survivor as multiple.

Candidate pairs are found with a sort-and-window sweep instead of a full O(k²)
scan: paths are sorted by the 1-Lipschitz-bounded projection
`Re(x₁) + Im(x₁)`, and a pair at inf-distance `d` differs by at most `2d` in
that key, so only pairs within a `2W` key window (`W` = the largest possible
pair tolerance) need the exact distance check. Typical cost is O(k log k);
the worst case (all keys within one window) degrades gracefully to an
O(k²) pairwise scan.

With `group_actions`, `orbit_merge!` additionally merges clusters sharing an orbit,
so `clusters` holds one entry per orbit. `multiplicity` is read off the proximity
clusters before that merge, so it reports the multiplicity of the root rather than
the size of its orbit.
"""
function cluster_solutions(
        path_results::Vector{PathResult}, atol::Float64, rtol::Float64, group_actions::GA,
    )::Tuple{Vector{Vector{Int}}, Vector{Int}} where {GA}
    n = length(path_results)
    multiplicity = zeros(Int, n)
    clusters = Vector{Int}[]

    # Collect successful indices
    success_idx = Int[i for i in 1:n if is_success(path_results[i])]
    isempty(success_idx) && return (clusters, multiplicity)

    k = length(success_idx)

    # Union-find over successful paths (indexed 1:k, mapping to success_idx)
    parent = collect(1:k)
    rank = zeros(Int, k)

    function find_root(x::Int)::Int
        while parent[x] != x
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        end
        return x
    end

    function union_roots!(a::Int, b::Int)::Nothing
        ra = find_root(a)
        rb = find_root(b)
        ra == rb && return nothing
        if rank[ra] < rank[rb]
            parent[ra] = rb
        elseif rank[ra] > rank[rb]
            parent[rb] = ra
        else
            parent[rb] = ra
            rank[ra] += 1
        end
        return nothing
    end

    # Precompute norms and projection keys. The key is 1-Lipschitz in each of
    # Re(x₁) and Im(x₁), so inf_distance(s1, s2) ≤ tol implies
    # |key1 - key2| ≤ 2 tol.
    norms = Vector{Float64}(undef, k)
    keys = Vector{Float64}(undef, k)
    max_norm = 0.0
    for j in 1:k
        sol = path_results[success_idx[j]].solution
        norms[j] = inf_norm(sol)
        keys[j] = isempty(sol) ? 0.0 : real(sol[1]) + imag(sol[1])
        max_norm = max(max_norm, norms[j])
    end
    # Largest tolerance any pair can have; window in key space is twice that.
    window = 2.0 * max(atol, rtol * max_norm)
    order = stable_sortperm(keys, isless)

    # Build edges: sorted sweep, comparing only pairs within the key window
    mergeable = BitVector(path_results[i].singular for i in success_idx)
    for a in 1:k
        j = order[a]
        sol_j = path_results[success_idx[j]].solution
        norm_j = norms[j]
        key_j = keys[j]
        for b in (a + 1):k
            l = order[b]
            keys[l] - key_j > window && break
            (mergeable[j] || mergeable[l]) || continue
            d = inf_distance(sol_j, path_results[success_idx[l]].solution)
            tol = max(atol, rtol * max(norm_j, norms[l]))
            if d <= tol
                union_roots!(j, l)
            end
        end
    end

    # Before any orbit merge, so the component sizes are the multiplicities.
    prox_root = Vector{Int}(undef, k)
    prox_size = zeros(Int, k)
    for j in 1:k
        root = find_root(j)
        prox_root[j] = root
        prox_size[root] += 1
    end
    for j in 1:k
        multiplicity[success_idx[j]] = prox_size[prox_root[j]]
    end

    if has_actions(group_actions)
        orbit_merge!(
            union_roots!, path_results, success_idx, prox_root, norms,
            atol, rtol, group_actions,
        )
    end

    # Extract connected components
    comp = Dict{Int, Vector{Int}}()
    for j in 1:k
        root = find_root(j)
        idx = success_idx[j]
        if haskey(comp, root)
            push!(comp[root], idx)
        else
            comp[root] = Int[idx]
        end
    end

    for cluster in values(comp)
        push!(clusters, cluster)
    end

    return (clusters, multiplicity)
end

"""
    orbit_merge!(do_union!, path_results, success_idx, prox_root, norms, atol, rtol, actions)

Merge proximity clusters that lie in a common orbit of `actions`, by calling
`do_union!(a, b)` for every pair of distinct cluster representatives found
equivalent. Only representatives are indexed.

Every representative is indexed before any is queried, and each is unioned with
every representative its images land on, so `actions` need only be a generating
set of the symmetry group rather than an enumeration of whole orbits.
"""
function orbit_merge!(
        do_union!::F, path_results::Vector{PathResult}, success_idx::Vector{Int},
        prox_root::Vector{Int}, norms::Vector{Float64},
        atol::Float64, rtol::Float64, actions::GA,
    )::Nothing where {F, GA}
    k = length(success_idx)
    d = length(path_results[success_idx[1]].solution)
    d == 0 && return nothing    # no coordinates, so the sweep already collapsed them
    tree = VoronoiTree{ComplexF64}(d; distance = InfNorm())
    reps = Int[j for j in 1:k if prox_root[j] == j]
    for j in reps
        insert!(tree, path_results[success_idx[j]].solution, j)
    end
    acts = as_group_actions(actions)
    for j in reps
        tol = max(atol, rtol * norms[j])
        apply_actions(acts, path_results[success_idx[j]].solution) do w
            l = search_in_radius(tree, w, tol)
            if !iszero(l) && l != j
                do_union!(j, l)
            end
            return false
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

"""
    AbstractResult

Supertype of what a [`solve`](@ref) route returns.
"""
abstract type AbstractResult end

"""
    AbstractSolutionResult

Supertype of the results that hold a set of solution points, each backed by a
[`PathResult`](@ref). `solutions`, `nsolutions`, `results`, `nresults` and
`real_solutions` are defined once for all of them against `path_results`.
"""
abstract type AbstractSolutionResult <: AbstractResult end

"""
    Result

What a path-tracking [`solve`](@ref) returns: one [`PathResult`](@ref) per tracked
path, [`npaths`](@ref) of them, with the successful endpoints clustered into
distinct solutions. A cluster of several paths is one singular solution of that
[`multiplicity`](@ref).

[`nresults`](@ref) and [`results`](@ref) see every distinct solution, singular or
not; [`nsolutions`](@ref) and [`solutions`](@ref) only the nonsingular ones.
[`path_results`](@ref) returns every path, failed and diverging ones included.
"""
struct Result <: AbstractSolutionResult
    path_results::Vector{PathResult}
    tracked_paths::Int
    seed::UInt32
    # clusters[i] = path indices of one solution, or of one orbit after `recluster`
    clusters::Vector{Vector{Int}}
    # Paths converging to the same point, independent of any orbit merge; 0 for non-success
    multiplicity::Vector{Int}
end

function Result(path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32)
    clusters, multiplicity = cluster_solutions(
        path_results, DEFAULT_CLUSTER_ATOL, DEFAULT_CLUSTER_RTOL, GroupActions(),
    )
    # Stamp each path with its multiplicity so `multiplicity(::PathResult)`
    # reports the cluster size without a back-reference to the `Result`.
    prs = PathResult[with_multiplicity(pr, multiplicity[i]) for (i, pr) in enumerate(path_results)]
    return Result(prs, tracked_paths, seed, clusters, multiplicity)
end

"""
    recluster(r::Result; group_actions = (), atol = DEFAULT_CLUSTER_ATOL,
              rtol = DEFAULT_CLUSTER_RTOL)

Redo the solution clustering of `r` and return the reclustered [`Result`](@ref).

With `group_actions` (one function or a chain of them, see
[`GroupActions`](@ref)), solutions in a common orbit are collapsed into one
cluster, so `nsolutions`, `results` and `solutions` count and return orbits rather
than individual points, represented by their lowest-numbered path.
`multiplicity` is unaffected by the collapse. The actions need only generate the
symmetry group: an orbit is collapsed whole even when each action returns a single
image, as long as the orbit's points are all present among the solutions.

`atol` and `rtol` set the merge tolerance: points are treated as one when their
infinity-norm distance is at most `max(atol, rtol * norm(solution))`. A pair is
merged by proximity only if at least one of the two endpoints is singular; two
regular roots are distinct solutions however close they lie. Orbit collapse uses the same tolerance to match
a solution against the image of another, and applies to regular endpoints too.

## Example
```julia
julia> @polyvar x y;

julia> r = solve(System([x^2 + y^2 - 5, x * y - 2]));

julia> nsolutions(r)
4

julia> nsolutions(recluster(r; group_actions = s -> ([s[2], s[1]],)))
2
```
"""
function recluster(
        r::Result;
        group_actions = (),
        atol::Float64 = DEFAULT_CLUSTER_ATOL,
        rtol::Float64 = DEFAULT_CLUSTER_RTOL,
    )::Result
    clusters, multiplicity = cluster_solutions(
        r.path_results, atol, rtol, as_group_actions(group_actions),
    )
    prs = PathResult[
        with_multiplicity(pr, multiplicity[i]) for (i, pr) in enumerate(r.path_results)
    ]
    return Result(prs, r.tracked_paths, r.seed, clusters, multiplicity)
end

"""
    path_results(r::Result)

The full vector of per-path [`PathResult`](@ref)s, including failures and
excess solutions. Use this for path-level diagnostics; `results(r)` returns
only the deduplicated successful solutions.
"""
path_results(r::Result)::Vector{PathResult} = r.path_results

# Index of one representative path per distinct solution. `Result` clusters a
# fixed path set afterwards, so several paths share one entry.
solution_indices(r::Result) = (first(c) for c in r.clusters)

"""
    Singularity.ANY
    Singularity.NONSINGULAR
    Singularity.SINGULAR

Which solutions [`results`](@ref) and [`nresults`](@ref) keep: all of them, only
the non-singular ones, or only the singular ones.
"""
@enumx Singularity::Int8 begin
    ANY
    NONSINGULAR
    SINGULAR
end

# One filter, so the four accessors above cannot drift apart.
@inline function passes_filter(
        pr::PathResult, only_real::Bool, singularity::Singularity.T,
        real_tol::Float64,
    )::Bool
    singularity == Singularity.NONSINGULAR && counts_as_singular(pr) && return false
    singularity == Singularity.SINGULAR && !counts_as_singular(pr) && return false
    only_real && !is_real(pr; real_tol = real_tol) && return false
    return true
end

"""
    seed(r::Result)

The random seed used to generate the start system, for reproducing the solve.
"""
seed(r::Result)::UInt32 = r.seed

"""
    npaths(r::Result) -> Int

The number of paths the solve tracked, failed and diverging ones included.
"""
npaths(r::Result)::Int = r.tracked_paths

"""
    failed(r::Result)

The path results whose tracking failed (see [`is_failed`](@ref)).
"""
failed(r::Result)::Vector{PathResult} = filter(is_failed, r.path_results)

"""
    at_infinity(r::Result)

The path results that diverged to infinity or zero (see [`is_at_infinity`](@ref)).
"""
at_infinity(r::Result)::Vector{PathResult} = filter(is_at_infinity, r.path_results)

"""
    nfailed(r::Result) -> Int

Number of paths whose tracking failed.
"""
nfailed(r::Result)::Int = count(is_failed, r.path_results)

"""
    ResultStatistics

Summary counts for a [`Result`](@ref), produced by [`statistics`](@ref).
Every field is an `Int`.
"""
struct ResultStatistics
    total::Int
    nonsingular::Int
    singular::Int
    real::Int
    real_nonsingular::Int
    real_singular::Int
    at_infinity::Int
    excess_solution::Int
    failed::Int
end

"""
    statistics(r::Result; real_tol = DEFAULT_REAL_TOL) -> ResultStatistics

Aggregate solution counts for `r` (deduplicated unique solutions, plus raw
per-path failure / at-infinity / excess counts).
"""
function statistics(r::Result; real_tol::Float64 = DEFAULT_REAL_TOL)::ResultStatistics
    n_nonsingular = nnonsingular(r)
    n_singular = nsingular(r)
    n_real_nonsingular = nreal(r; real_tol = real_tol)
    n_real_singular = nresults(r; only_real = true, singularity = Singularity.SINGULAR, real_tol = real_tol)
    return ResultStatistics(
        n_nonsingular + n_singular,
        n_nonsingular,
        n_singular,
        n_real_nonsingular + n_real_singular,
        n_real_nonsingular,
        n_real_singular,
        nat_infinity(r),
        nexcess_solutions(r),
        nfailed(r),
    )
end

"""
    finalize_result(path_results, tracked_paths, seed, excess_checkers) -> Result

Shared tail of every `solve!` method: reclassify excess solutions of an
overdetermined solve (a no-op when `excess_checkers` is empty, which is what a
square solve carries), then assemble the `Result`.
"""
function finalize_result(
        path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32,
        excess_checkers::ExcessCheckers,
    )::Result
    check_excess_solutions!(path_results, excess_checkers)
    return Result(path_results, tracked_paths, seed)
end

function Base.show(io::IO, r::Result)
    n_nonsing = nnonsingular(r)
    n_real = nreal(r)
    n_sing = nsingular(r)
    print(io, "Result with ", r.tracked_paths, " tracked paths\n")
    print(io, " • ", n_nonsing, " non-singular solutions (", n_real, " real)\n")
    if n_sing > 0
        print(io, " • ", n_sing, " singular solutions\n")
    end
    n_excess = nexcess_solutions(r)
    if n_excess > 0
        print(io, " • ", n_excess, " excess solutions\n")
    end
    n_at_inf = nat_infinity(r)
    n_failed = nfailed(r)
    if n_failed > 0
        print(io, " • ", n_failed, " paths failed\n")
    end
    if n_at_inf > 0
        print(io, " • ", n_at_inf, " paths at infinity\n")
    end
    return nothing
end

"""
    nresults(r; only_real = false, singularity = Singularity.ANY, real_tol = 1e-6) -> Int

The number of distinct solutions of `r`, singular and nonsingular, that pass the
filters: `singularity` is a [`Singularity`](@ref) value, and `only_real` keeps
the solutions [`is_real`](@ref) accepts at `real_tol`.
"""
function nresults(
        r::AbstractSolutionResult;
        only_real::Bool = false,
        singularity::Singularity.T = Singularity.ANY,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Int
    prs = path_results(r)
    n = 0
    for i in solution_indices(r)
        passes_filter(prs[i], only_real, singularity, real_tol) && (n += 1)
    end
    return n
end

# A result over a selection of a `ResultIterator` holds a subsequence of `1:n`, so
# a path number is not always its position. Contiguous numbering hits the first branch; results
# whose paths carry no number (0) can only be addressed positionally.
function path_position(r::Result, i::Int)::Int
    prs = r.path_results
    checkbounds(Bool, prs, i) && path_number(prs[i]) == i && return i
    if isempty(prs) || path_number(first(prs)) == 0
        checkbounds(prs, i)
        return i
    end
    j = findfirst(pr -> path_number(pr) == i, prs)
    j === nothing && throw(BoundsError(prs, i))
    return j
end

"""
    multiplicity(r, i) -> Int

Multiplicity of path `i`: the number of paths that converged to the same point.
Returns 0 for non-success paths. Unaffected by an orbit merge, so it reports the
multiplicity of the solution even after [`recluster`](@ref) with a group action.
"""
multiplicity(r::Result, i::Int)::Int = r.multiplicity[path_position(r, i)]

"""
    clusters(r::Result) -> Vector{Vector{PathResult}}

The deduplication partition of the successful paths: one group of
[`PathResult`](@ref)s per unique solution, each led by its representative and in
the order an unfiltered [`results`](@ref) returns them. After [`recluster`](@ref)
with a group action each group is one orbit.

[`results`](@ref) returns only the representatives, `results(r;
multiple_results = true)` every member but ungrouped.
"""
clusters(r::Result)::Vector{Vector{PathResult}} =
    Vector{PathResult}[PathResult[r.path_results[i] for i in cl] for cl in r.clusters]

"""
    cluster_of(r::Result, i::Int) -> Vector{PathResult}

The group of [`PathResult`](@ref)s that path `i` was deduplicated into, `i`
included, representative first. Empty when path `i` did not succeed.

After [`recluster`](@ref) with a group action this is the orbit of solution `i`,
so `cluster_of(r, path_number(pr))` gets the symmetric partners of `pr`.
"""
function cluster_of(r::Result, i::Int)::Vector{PathResult}
    pos = path_position(r, i)
    for cl in r.clusters
        if pos in cl
            return PathResult[r.path_results[j] for j in cl]
        end
    end
    return PathResult[]
end

"""
    results(r; only_real = false, singularity = Singularity.ANY,
            multiple_results = false, real_tol = 1e-6) -> Vector{PathResult}

The [`PathResult`](@ref)s of the distinct solutions of `r` that pass the filters:
`singularity` is a [`Singularity`](@ref) value, and `only_real` keeps the
solutions [`is_real`](@ref) accepts at `real_tol`. One representative per
solution by default; `multiple_results = true` returns every successful path of
each solution.
"""
function results(
        r::AbstractSolutionResult;
        only_real::Bool = false,
        singularity::Singularity.T = Singularity.ANY,
        multiple_results::Bool = false,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{PathResult}
    prs = path_results(r)
    out = PathResult[]
    idxs = multiple_results ? eachindex(prs) : solution_indices(r)
    for i in idxs
        pr = prs[i]
        multiple_results && !is_success(pr) && continue
        passes_filter(pr, only_real, singularity, real_tol) &&
            push!(out, pr)
    end
    return out
end

"""
    solutions(r; only_real = false, real_tol = 1e-6) -> Vector{Vector{ComplexF64}}

The distinct nonsingular solutions of `r`; `only_real` keeps those
[`is_real`](@ref) accepts at `real_tol`. Singular solutions are never included:
`results(r; singularity = Singularity.SINGULAR)` returns them.
"""
function solutions(
        r::AbstractSolutionResult;
        only_real::Bool = false, real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{Vector{ComplexF64}}
    prs = path_results(r)
    out = Vector{ComplexF64}[]
    for i in solution_indices(r)
        pr = prs[i]
        counts_as_singular(pr) && continue
        only_real && !is_real(pr; real_tol = real_tol) && continue
        push!(out, pr.solution)
    end
    return out
end

"""
    real_solutions(r; real_tol = 1e-6) -> Vector{Vector{Float64}}

The real parts of the distinct nonsingular solutions of `r` that
[`is_real`](@ref) accepts at `real_tol`.
"""
function real_solutions(
        r::AbstractSolutionResult; real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{Vector{Float64}}
    prs = path_results(r)
    out = Vector{Float64}[]
    for i in solution_indices(r)
        pr = prs[i]
        counts_as_singular(pr) && continue
        is_real(pr; real_tol = real_tol) && push!(out, Float64.(real.(pr.solution)))
    end
    return out
end

"""
    nsolutions(r) -> Int

The number of distinct nonsingular solutions of `r`, the length of
[`solutions`](@ref). [`nresults`](@ref) counts the singular ones too.
"""
nsolutions(r::AbstractSolutionResult)::Int = nnonsingular(r)

"""
    nsingular(r) -> Int

The number of distinct singular solutions of `r`, each counted once whatever its
[`multiplicity`](@ref).
"""
nsingular(r::AbstractSolutionResult)::Int = nresults(r; singularity = Singularity.SINGULAR)

"""
    nnonsingular(r) -> Int

The number of distinct nonsingular solutions of `r`; equal to
[`nsolutions`](@ref).
"""
nnonsingular(r::AbstractSolutionResult)::Int = nresults(r; singularity = Singularity.NONSINGULAR)

"""
    nat_infinity(r::Result) -> Int

The number of paths that diverged, to infinity or to a coordinate zero (see
[`is_at_infinity`](@ref)). Counts paths, not distinct points.
"""
nat_infinity(r::Result)::Int = count(is_at_infinity, r.path_results)

"""
    nexcess_solutions(r) -> Int

Number of paths whose endpoint solves the squared-up randomized system but not
the original overdetermined system. Always 0 for square systems.
"""
nexcess_solutions(r::Result)::Int = count(is_excess_solution, r.path_results)

"""
    nreal(r; real_tol = 1e-6) -> Int

The number of distinct nonsingular solutions of `r` that [`is_real`](@ref)
accepts at `real_tol`, the length of [`real_solutions`](@ref).
"""
nreal(r::AbstractSolutionResult; real_tol::Float64 = DEFAULT_REAL_TOL)::Int =
    nresults(r; only_real = true, singularity = Singularity.NONSINGULAR, real_tol = real_tol)

# Points are owned copies, never aliases.
start_points(
    starts::AbstractVector{<:AbstractVector{<:Number}},
)::Vector{Vector{ComplexF64}} = [Vector{ComplexF64}(ComplexF64.(s)) for s in starts]
start_points(r::Result)::Vector{Vector{ComplexF64}} = [copy(s) for s in solutions(r)]
start_points(x) = bad_starts(x)
