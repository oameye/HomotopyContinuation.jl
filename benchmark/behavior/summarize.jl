# Run every workload of a source tree and write what it computed as TOML, for
# `compare.jl` to diff against the summary of another tree. Run it in the
# certification test environment of the tree being summarized, so that the
# package code under test is that tree's:
#
#   julia --project=<tree>/lib/HomotopyContinuationCertification/test \
#       benchmark/behavior/summarize.jl <tree> <output.toml>
#
# Each workload's facts fall into four tables, which `compare.jl` treats
# differently: `exact` (counts, codes, strings), `steps` (step and iteration
# counts), `approx` (floating-point values) and `sets` (point multisets).

using HomotopyContinuation
using HomotopyContinuationCertification: HomotopyContinuationCertification as HCC
using Random: Random
using TOML: TOML

length(ARGS) == 2 || error("usage: summarize.jl <tree> <output.toml>")
const TREE = abspath(ARGS[1])
include(joinpath(TREE, "workloads", "workloads.jl"))
include(joinpath(TREE, "lib", "HomotopyContinuationCertification", "workloads.jl"))

struct Facts
    exact::Dict{String, Any}
    steps::Dict{String, Any}
    approx::Dict{String, Any}
    sets::Dict{String, Any}
end

Facts() = Facts(Dict(), Dict(), Dict(), Dict())

key(prefix, name) = isempty(prefix) ? string(name) : string(prefix, ".", name)

floats(x::Number) = Float64[real(x), imag(x)]
floats(v::AbstractArray{<:Number}) = collect(Iterators.flatten(floats(ComplexF64(z)) for z in vec(v)))

exact!(f::Facts, prefix, name, value) = (f.exact[key(prefix, name)] = value)
steps!(f::Facts, prefix, name, value) = (f.steps[key(prefix, name)] = value)
approx!(f::Facts, prefix, name, value) = (f.approx[key(prefix, name)] = floats(value))
set!(f::Facts, prefix, name, points) =
    (f.sets[key(prefix, name)] = sort!([floats(p) for p in points]))

function record!(f::Facts, prefix, x)
    exact!(f, prefix, "type", string(nameof(typeof(x))))
    return f
end
record!(f::Facts, prefix, x::Union{Bool, Integer, AbstractString}) = exact!(f, prefix, "value", x)
record!(f::Facts, prefix, x::Number) = approx!(f, prefix, "value", x)
record!(f::Facts, prefix, x::Expression) = exact!(f, prefix, "value", string(x))
record!(f::Facts, prefix, x::Enum) = exact!(f, prefix, "value", string(x))
record!(f::Facts, prefix, x::AbstractVector{<:Integer}) = exact!(f, prefix, "value", collect(x))
record!(f::Facts, prefix, x::AbstractArray{<:Number}) = approx!(f, prefix, "value", x)
record!(f::Facts, prefix, x::AbstractVector{Expression}) = exact!(f, prefix, "value", string.(x))
record!(f::Facts, prefix, x::AbstractVector{<:AbstractVector{<:Number}}) = set!(f, prefix, "points", x)
record!(f::Facts, prefix, x::ResultStatistics) = exact!(f, prefix, "value", sprint(show, x))

function record!(f::Facts, prefix, x::Union{Tuple, AbstractVector})
    for (i, y) in enumerate(x)
        record!(f, key(prefix, i), y)
    end
    return f
end

function record!(f::Facts, prefix, d::AbstractDict)
    for k in sort!(collect(keys(d)); by = string)
        record!(f, key(prefix, string(k)), d[k])
    end
    return f
end

# The printed form of a system orders its terms by hash, so a system is pinned
# down by its value and Jacobian at a fixed generic point instead.
function record!(f::Facts, prefix, F::System)
    exact!(f, prefix, "nvariables", nvariables(F))
    exact!(f, prefix, "nparameters", nparameters(F))
    point(n, shift) = [complex(0.3 + 0.1k, shift - 0.07k) for k in 1:n]
    x, p = point(nvariables(F), 0.2), point(nparameters(F), -0.4)
    approx!(f, prefix, "evaluate", evaluate(F, x, p))
    return approx!(f, prefix, "jacobian", jacobian(F, x, p))
end

function record!(f::Facts, prefix, L::LinearSubspace)
    exact!(f, prefix, "dim", dim(L))
    exact!(f, prefix, "codim", codim(L))
    return exact!(f, prefix, "ambient_dim", ambient_dim(L))
end

function record!(f::Facts, prefix, paths::AbstractVector{PathResult})
    successes = filter(is_success, paths)
    exact!(f, prefix, "npaths", length(paths))
    for code in sort!(unique(string.(return_code.(paths))))
        exact!(f, prefix, "code.$code", count(p -> string(return_code(p)) == code, paths))
    end
    exact!(f, prefix, "nsingular", count(is_singular, paths))
    exact!(f, prefix, "nat_infinity", count(is_at_infinity, paths))
    exact!(f, prefix, "nreal", count(is_real, successes))
    exact!(f, prefix, "winding_numbers", sort!(winding_number.(paths)))
    exact!(f, prefix, "multiplicities", sort!(multiplicity.(successes)))
    # Paths without distinct numbers, as in monodromy, are listed by step count
    # so that the order they were found in does not matter.
    numbers = path_number.(paths)
    ordered = allunique(numbers) ? paths[sortperm(numbers)] : paths[sortperm(steps.(paths))]
    steps!(f, prefix, "total", sum(steps, paths; init = 0))
    steps!(f, prefix, "per_path", steps.(ordered))
    return set!(f, prefix, "solutions", solution.(successes))
end

function record!(f::Facts, prefix, r::Result)
    exact!(f, prefix, "nresults", nresults(r))
    exact!(f, prefix, "nsolutions", nsolutions(r))
    exact!(f, prefix, "nnonsingular", nnonsingular(r))
    exact!(f, prefix, "nreal_solutions", nreal(r))
    exact!(f, prefix, "nexcess_solutions", nexcess_solutions(r))
    exact!(f, prefix, "nfailed", nfailed(r))
    exact!(f, prefix, "ntracked", ntracked(r))
    exact!(f, prefix, "seed", Int(seed(r)))
    return record!(f, key(prefix, "paths"), path_results(r))
end

function record!(f::Facts, prefix, m::MonodromyResult)
    exact!(f, prefix, "return_code", string(return_code(m)))
    exact!(f, prefix, "is_heuristic_stop", is_heuristic_stop(m))
    exact!(f, prefix, "nsolutions", nsolutions(m))
    exact!(f, prefix, "ncertified_distinct", ncertified_distinct(m))
    exact!(f, prefix, "ndiscarded_uncertified", ndiscarded_uncertified(m))
    approx!(f, prefix, "trace", trace(m))
    p = parameters(m)
    p isa LinearSubspace ? record!(f, key(prefix, "parameters"), p) :
        approx!(f, prefix, "parameters", p)
    exact!(f, prefix, "permutations_size", collect(size(permutations(m))))
    return record!(f, key(prefix, "paths"), path_results(m))
end

function record!(f::Facts, prefix, W::WitnessSet)
    exact!(f, prefix, "degree", degree(W))
    exact!(f, prefix, "dim", dim(W))
    exact!(f, prefix, "codim", codim(W))
    exact!(f, prefix, "irreducibility", string(is_irreducible(W)))
    return set!(f, prefix, "points", points(W))
end

function record!(f::Facts, prefix, N::NumericalIrreducibleDecomposition)
    exact!(f, prefix, "ncomponents", ncomponents(N))
    exact!(f, prefix, "unresolved_degree", unresolved_degree(N))
    for (d, ds) in degrees(N)
        exact!(f, prefix, "degrees.dim$d", sort(ds))
    end
    for (d, Ws) in witness_sets(N)
        set!(f, prefix, "points.dim$d", reduce(vcat, points.(Ws)))
    end
    return f
end

function record!(f::Facts, prefix, info::PathInfo)
    exact!(f, prefix, "is_success", is_success(info))
    steps!(f, prefix, "accepted", accepted_steps(info))
    return steps!(f, prefix, "rejected", rejected_steps(info))
end

function record!(f::Facts, prefix, r::NewtonResult)
    exact!(f, prefix, "return_code", string(r.return_code))
    steps!(f, prefix, "iters", r.iters)
    return approx!(f, prefix, "solution", solution(r))
end

function record!(f::Facts, prefix, pair::StartPair)
    exact!(f, prefix, "found", pair.found)
    exact!(f, prefix, "is_parameterized", is_parameterized(pair))
    approx!(f, prefix, "x", pair.x)
    return approx!(f, prefix, "p", pair.p)
end

function record!(f::Facts, prefix, U::UniquePoints)
    exact!(f, prefix, "length", length(U))
    return exact!(f, prefix, "ids", sort!(collect(U)))
end

function record!(f::Facts, prefix, R::HCC.CertificationResult)
    exact!(f, prefix, "ncandidates", HCC.ncandidates(R))
    exact!(f, prefix, "ncertified", HCC.ncertified(R))
    exact!(f, prefix, "nreal_certified", HCC.nreal_certified(R))
    exact!(f, prefix, "ncomplex_certified", HCC.ncomplex_certified(R))
    exact!(f, prefix, "ndistinct_certified", HCC.ndistinct_certified(R))
    exact!(f, prefix, "ndistinct_real_certified", HCC.ndistinct_real_certified(R))
    return set!(f, prefix, "distinct_solutions", HCC.distinct_solutions(R))
end

function record!(f::Facts, prefix, d::HCC.DistinctCertifiedSolutions)
    exact!(f, prefix, "ncertified_distinct", HCC.ncertified_distinct(d))
    exact!(f, prefix, "nprocessed", HCC.nprocessed(d))
    exact!(f, prefix, "nduplicates", HCC.nduplicates(d))
    exact!(f, prefix, "nnotcertified", HCC.nnotcertified(d))
    return set!(f, prefix, "solutions", HCC.solutions(d))
end

function record!(f::Facts, prefix, R::HCC.IteratorCertificationResult)
    for count in (
            HCC.nstart_solutions, HCC.ntracked, HCC.ncandidates, HCC.ncertified,
            HCC.nreal_certified, HCC.ncomplex_certified, HCC.nnotcertified,
            HCC.ndistinct_certified, HCC.ndistinct_real_certified,
            HCC.ndistinct_complex_certified, HCC.nleaves, HCC.max_leaf_size,
            HCC.oversized_leaves, HCC.unsplittable_leaves, HCC.nleaf_splits,
        )
        exact!(f, prefix, string(nameof(count)), count(R))
    end
    return f
end

# A saved certificate file prints interval enclosures whose last digits are
# arithmetic noise; its summary section holds the counts.
function record!(f::Facts, prefix, text::String)
    exact!(f, prefix, "nlines", countlines(IOBuffer(text)))
    summary = first(split(text, "## Certificates"))
    return exact!(f, prefix, "summary", summary)
end

# These workloads pass no seed, so the solver draws one from `RandomDevice` and
# its random start system, and hence its path steps, change from run to run.
const UNSEEDED = (:default_solve, :parameter_homotopy_solve)

# Some workloads sample from the global RNG, such as `find_start_pair`, so it is
# reset before each one and a workload's result does not depend on its position.
function summarize(run, name::Symbol)
    f = Facts()
    Random.seed!(0x5eed)
    try
        record!(f, "", redirect_stdout(() -> run(Val(name)), devnull))
    catch err
        exact!(f, "", "error", string(nameof(typeof(err))))
    end
    if name in UNSEEDED
        filter!(fact -> !endswith(first(fact), "seed"), f.exact)
        empty!(f.steps)
    end
    table = Dict{String, Any}()
    for (kind, facts) in (
            ("exact", f.exact), ("steps", f.steps), ("approx", f.approx), ("sets", f.sets),
        )
        isempty(facts) || (table[kind] = facts)
    end
    return table
end

summary = Dict{String, Any}("julia" => string(VERSION))
for name in Workloads.workloads()
    summary[string(name)] = summarize(Workloads.run, name)
end
for name in CertificationWorkloads.workloads()
    summary["certification." * string(name)] = summarize(CertificationWorkloads.run, name)
end
open(io -> TOML.print(io, summary; sorted = true), ARGS[2], "w")
