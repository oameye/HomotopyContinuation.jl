"""
    NumericalAlgebraicGeometry

Witness sets of the solution sets of polynomial systems, computed with
HomotopyContinuation: [`Witness`](@ref) computes one for a given dimension,
[`Regeneration`](@ref) one for every dimension, and [`Decomposition`](@ref) the
numerical irreducible decomposition. [`membership`](@ref), `trace_test` and
`intersect` work on a [`WitnessSet`](@ref).
"""
module NumericalAlgebraicGeometry

using LinearAlgebra: LinearAlgebra as LA
using Random: Random
import MultivariatePolynomials as MP
using EnumX: @enumx

using HomotopyContinuation
using HomotopyContinuation: RunSettings, executor, show_progress, AbstractAlgorithm,
    AbstractResult, PathWork, WorkerPool, map_paths, NoReport, StepReport, NoStop,
    make_progress, NoProgress, next_progress!, random_gamma, on_chart!, is_homogeneous,
    find_start_pair, rebase, chart, SubspaceTracker, StraightLineHomotopy, TrackerCode,
    inf_distance, euclidean_norm
using StraightLinePrograms: stable_sort!, stable_sortperm, isgreater_than, variable,
    as_variables
import HomotopyContinuation: solve, trace_test, system, linear_subspace, solutions,
    degrees, dim, codim, return_code, seed, path_worker, algorithm_tracker_options,
    algorithm_endgame_options
import MultivariatePolynomials: degree

include("utils.jl")
include("witness_set.jl")
include("regeneration.jl")
include("u_homotopy.jl")
include("membership.jl")
include("intersection.jl")
include("decomposition.jl")

# The run keywords enter here for the problems this package owns, as in
# HomotopyContinuation for systems and homotopies.
function solve(problem::Union{WitnessSet, AbstractVector{<:WitnessSet}}, args...; run...)
    any(a -> a isa RunSettings, args) && throw(MethodError(solve, (problem, args...)))
    return solve(problem, args..., RunSettings(; run...))
end

export Witness, Membership, Regeneration, Intersection, Decomposition, EquationSorting
export WitnessSet, membership, MembershipCode, WitnessSetCode
export undecided_points, undecided_queries, nlost_paths
export irreducibility, Irreducibility
export NumericalIrreducibleDecomposition, ncomponents, witness_sets
export irreducible_components, unresolved_witness_sets, unresolved_degree, DecompositionCode

end
