############
## Result ##
############

"""
    MonodromyResult

Contains the result of a [`Monodromy`](@ref) computation.
"""
struct MonodromyResult{P, LP} <: AbstractSolutionResult
    returncode::MonodromyCode.T
    results::Vector{PathResult}
    parameters::P
    loops::Vector{MonodromyLoop{LP}}
    statistics::MonodromyStatistics
    equivalence_classes::Bool
    duplicate_check::DuplicateCheck.T
    seed::UInt32
    has_trace_test::Bool
    # Read only when `has_trace_test` holds.
    trace_residual::Float64
end

"""
    ParameterMonodromyResult
    SubspaceMonodromyResult

The two shapes a [`MonodromyResult`](@ref) comes in: loops based at a parameter
vector, and loops based at the linear subspace a parameter-free system was
intersected with.
"""
const ParameterMonodromyResult =
    MonodromyResult{Vector{ComplexF64}, Vector{ComplexF64}}

const SubspaceMonodromyResult =
    MonodromyResult{LinearSubspace{ComplexF64}, LinearSubspace{ComplexF64}}

function Base.show(io::IO, result::MonodromyResult)
    println(io, "MonodromyResult")
    println(io, "="^length("MonodromyResult"))
    println(io, "• return_code → ", result.returncode)
    if result.equivalence_classes
        println(io, "• $(nsolutions(result)) classes of solutions (modulo group action)")
    else
        println(io, "• $(nsolutions(result)) solutions")
    end
    println(io, "• $(result.statistics.tracked_loops[]) tracked loops")
    print(io, "• random_seed → ", sprint(show, result.seed))
    if result.has_trace_test
        print(io, "\n• trace_residual → ", sprint(show, result.trace_residual))
    end
    return
end

"""
    is_heuristic_stop(result::MonodromyResult)

Returns true if the monodromy computation stopped due to the heuristic.
"""
is_heuristic_stop(result::MonodromyResult)::Bool =
    result.returncode == MonodromyCode.HEURISTIC_STOP

"""
    return_code(result::MonodromyResult)::MonodromyCode.T

Return why the monodromy computation stopped: `MonodromyCode.SUCCESS`,
`HEURISTIC_STOP`, `TIMEOUT`, `TERMINATED_CALLBACK`, `INVALID_STARTVALUE` or
`INTERRUPTED`.
"""
return_code(result::MonodromyResult)::MonodromyCode.T = result.returncode

"""
    ncertified(R) -> Int

The number of solution candidates of `R` that certified, duplicates included.
Methods are defined for a [`MonodromyResult`](@ref) and for the results of the
certification package.

For a `MonodromyResult` the candidates are the tracked endpoints: the
[`nsolutions`](@ref) solutions that certified as pairwise distinct plus the
endpoints that certified as one of them. With `equivalence_classes = true` the
distinct solutions are one point per orbit found, but whether two of them lie in
the same orbit is still decided by distance. Throws an `ArgumentError` unless the
run used `duplicate_check = DuplicateCheck.CERTIFIED`.
"""
function ncertified end

function ncertified(r::MonodromyResult)::Int
    r.duplicate_check == DuplicateCheck.CERTIFIED || throw(
        ArgumentError(
            "the run did not certify its solutions; pass " *
                "`duplicate_check = DuplicateCheck.CERTIFIED` to `Monodromy`.",
        ),
    )
    return nresults(r) + r.statistics.certified_duplicates[]
end

"""
    ndiscarded_uncertified(result::MonodromyResult)

Return the number of tracked endpoints that were discarded because they failed
certification, which is `0` unless the run used `duplicate_check = DuplicateCheck.CERTIFIED`.
"""
ndiscarded_uncertified(r::MonodromyResult)::Int = r.statistics.uncertified_discards[]

"""
    path_results(result::MonodromyResult)

Returns the computed [`PathResult`](@ref)s, one per distinct solution.
"""
path_results(r::MonodromyResult)::Vector{PathResult} = r.results

# Monodromy dedups during the run through `UniquePoints`, so `results` already
# holds one entry per distinct solution and every index is a representative.
solution_indices(r::MonodromyResult) = eachindex(r.results)

"""
    base_point(result::MonodromyResult)

The point of the loops' base: the parameter vector of a parameter monodromy, or
the [`LinearSubspace`](@ref) of a subspace monodromy. The solutions of `result`
lie over it.
"""
base_point(r::MonodromyResult) = r.parameters

"""
    seed(result::MonodromyResult)

Return the random seed used for the computations.
"""
seed(r::MonodromyResult)::UInt32 = r.seed

"""
    has_trace_test(result::MonodromyResult) -> Bool

Whether `result` carries a conclusive trace test, which [`trace_residual`](@ref)
then returns. `false` for a parameter monodromy, where the test does not apply,
and when a path of the last loop is missing from the sum.
"""
has_trace_test(r::MonodromyResult)::Bool = r.has_trace_test

"""
    trace_residual(result::MonodromyResult) -> Float64

The relative deviation from collinearity of the traces in the last trace test of
a subspace monodromy: the smallest over the largest singular value of the trace
matrix, which vanishes for a complete witness set. Throws an `ArgumentError`
unless [`has_trace_test`](@ref) holds.
"""
function trace_residual(r::MonodromyResult)::Float64
    r.has_trace_test || throw(
        ArgumentError(
            "the monodromy run carries no conclusive trace test; check " *
                "`has_trace_test(result)` first.",
        ),
    )
    return r.trace_residual
end

"""
    permutations(r::MonodromyResult; reduced = true)

Return the permutations of the solutions that are induced by tracking over the
loops, as a matrix whose columns are permutations. If `reduced = false`, all
recorded permutations are returned; otherwise repetitions are removed.
If a solution was not tracked in a loop, the corresponding entry is 0.
"""
function permutations(r::MonodromyResult; reduced::Bool = true)::Matrix{Int}
    π = reduced ? unique(r.statistics.permutations) : r.statistics.permutations
    N = nresults(r)
    for πⱼ in π
        N = max(N, length(πⱼ))
        isempty(πⱼ) || (N = max(N, maximum(πⱼ)))
    end

    A = zeros(Int, N, length(π))
    for (j, πⱼ) in enumerate(π), i in eachindex(πⱼ)
        A[i, j] = πⱼ[i]
    end
    return A
end
