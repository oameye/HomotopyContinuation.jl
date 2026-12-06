using Test
using HomotopyContinuation

# The exported names, frozen: a change to this list is a change to the public API.
const EXPORTED = [
    "@polyvar", "@unique_var", "@var", "AffineChartHomotopy", "CompileMode",
    "Completeness", "CompositionSystem", "Continuation", "Decomposition",
    "DecompositionCode", "DistributedExecutor", "DuplicateCheck", "EndgameOptions",
    "EndgameTracker", "EquationSorting", "EuclideanNorm", "Expression",
    "ExtrinsicDescription", "ExtrinsicSubspaceHomotopy", "FixedParameterHomotopy",
    "FixedParameterSystem", "GroupActions", "Homotopy", "HomotopyContinuation",
    "InfNorm", "Intersection", "IntrinsicDescription", "IntrinsicSubspaceHomotopy",
    "Irreducibility", "LinearSubspace", "Membership", "MembershipCode", "Monodromy",
    "MonodromyCode", "MonodromyResult", "NewtonCache", "NewtonResult",
    "NewtonReturnCode", "NumericalIrreducibleDecomposition", "ParameterHomotopy",
    "PathInfo", "PathResult", "PathResultCode", "PathStep", "Polyhedral",
    "Regeneration", "Result", "ResultIterator", "ResultStatistics", "ReuseLoops",
    "SemialgebraicSetsHCSolver", "Serial", "Singularity", "StartPair", "SubspaceCoords",
    "Sweep", "SymmetricGroup", "System", "Threaded", "TotalDegree", "TraceTest",
    "TraceTestCode", "TraceTestResult", "Tracker", "TrackerOptions", "UniquePoints",
    "Witness", "WitnessSet", "WitnessSetCode", "accepted_steps", "accuracy",
    "add_point!", "ambient_dim", "at_infinity", "base_point", "cluster_of", "clusters",
    "codim", "coefficients", "coeffs_as_dense_poly", "compose", "condition_jacobian",
    "coord_change", "degree", "degrees", "dense_poly", "differentiate", "dim",
    "equation_scales", "evaluate", "excess_residual_tol", "expand",
    "exponents_coefficients", "expressions", "extrinsic", "failed", "find_start_pair",
    "fix_parameters", "geodesic", "geodesic_distance", "get_solution!",
    "has_trace_test", "horner", "independent_normal", "intrinsic", "irreducibility",
    "irreducible_components", "is_at_infinity", "is_excess_solution", "is_failed",
    "is_heuristic_stop", "is_linear", "is_nonsingular", "is_parameterized",
    "is_polynomial", "is_real", "is_singular", "is_success", "jacobian",
    "last_path_point", "linear_subspace", "membership", "mixed_volume", "monomials",
    "multiplicities", "multiplicity", "nat_infinity", "ncertified", "ncomponents",
    "ndiscarded_uncertified", "newton", "nexcess_solutions", "nfailed", "nlost_paths",
    "nnonsingular", "nparameters", "npaths", "nreal", "nresults", "nsingular",
    "nsolutions", "num_den", "nvariables", "on_affine_chart", "parameters", "path_info",
    "path_iterator", "path_number", "path_results", "path_table", "permutations",
    "poly_from_exponents_coefficients", "rand_poly", "rand_subspace", "rand_subspace!",
    "read_parameters", "read_solutions", "real_solutions", "recluster",
    "rejected_steps", "residual", "restrict", "result_iterator", "results",
    "return_code", "satisfies_triangle_inequality", "search_in_radius", "seed",
    "select_paths", "selection", "set_parameters!", "set_solution!", "set_subspaces!",
    "slice", "solution", "solutions", "solve", "start_solution", "start_solutions",
    "statistics", "steps", "subs", "system", "to_dict", "to_number",
    "total_degree_start_solutions", "trace", "trace_residual", "trace_test", "track",
    "track!", "translate", "undecided_points", "undecided_queries", "unique_points",
    "unresolved_degree", "unresolved_witness_sets", "valuation", "variable_groups",
    "variables", "verify_solution_completeness", "weighted_normal", "winding_number",
    "with_linear_subspace_homotopy", "witness_sets", "write_parameters",
    "write_solutions",
]

# Not exported, declared `@public`: the extension interface.
const PUBLIC = [
    "AbstractCertifiedCandidate", "AbstractCertifiedSolutions", "AbstractExecutor",
    "AbstractHomotopy", "AbstractResult", "AbstractSolutionResult", "AddSolutionCode",
    "ComplexDF64", "DEFAULT_REAL_TOL", "DoubleF64", "EndgameCode", "EndpointRtol",
    "InstructionSequence", "Interpreter", "MatrixWorkspace", "ModelKit", "NoProgress", "PathWork",
    "TaylorVector", "TrackerCode", "WeightedNorm", "WorkerPool", "apply_row_scaling!",
    "euclidean_distance", "euclidean_norm", "evaluate!", "evaluate_and_jacobian!",
    "execute!", "factorize!", "foreach_path", "inf_distance", "inf_norm",
    "instruction_sequences", "iterative_refinement!", "make_progress",
    "make_progress_spinner", "map_paths", "map_queue!", "monodromy_certified_endpoint",
    "monodromy_certified_solutions", "monodromy_certify_candidate",
    "monodromy_file_certified!", "next_progress!", "replay_ntasks",
    "skeel_row_scaling!", "start_parameters!", "stops_after", "target_parameters!",
    "taylor!", "updated!", "weighted_distance", "weighted_norm", "with_loop_trackers",
    "with_worker_state",
]

# The docstring lookup of `Docs.hasdoc`, which Julia 1.10 lacks.
has_docstring(m::Module, name::Symbol) =
    any(mod -> haskey(Docs.meta(mod), Docs.Binding(m, name)), Docs.modules)

@testset "frozen export list" begin
    exported = string.(filter(n -> Base.isexported(HomotopyContinuation, n), names(HomotopyContinuation)))
    @test setdiff(exported, EXPORTED) == String[]
    @test setdiff(EXPORTED, exported) == String[]
end

# `@public` takes effect from Julia 1.11 on.
if isdefined(Base, :ispublic)
    @testset "frozen public list" begin
        public = string.(filter(n -> !Base.isexported(HomotopyContinuation, n), names(HomotopyContinuation)))
        @test setdiff(public, PUBLIC) == String[]
        @test setdiff(PUBLIC, public) == String[]
    end
end

@testset "every exported and public name has a docstring" begin
    undocumented = filter(n -> !has_docstring(HomotopyContinuation, Symbol(n)), [EXPORTED; PUBLIC])
    @test undocumented == String[]
end
