## Monodromy solver.

@enumx MonodromyCode::Int8 begin
    IN_PROGRESS
    SUCCESS
    HEURISTIC_STOP
    TIMEOUT
    TERMINATED_CALLBACK
    INVALID_STARTVALUE
    INTERRUPTED
end

@enumx ReuseLoops::Int8 begin
    ALL
    RANDOM
    NONE
end

@enumx DuplicateCheck::Int8 begin
    HEURISTIC
    CERTIFIED
end

"""
    AddSolutionCode

The verdict on a solution offered to an accumulator of certified-distinct solutions:
`CERTIFIED_DISTINCT` (certified, and distinct from every stored solution), `DUPLICATE`
(certified, and the same true solution as a stored one) or `NOT_CERTIFIED`.
"""
@enumx AddSolutionCode::Int8 begin
    CERTIFIED_DISTINCT
    DUPLICATE
    NOT_CERTIFIED
end

@noinline certification_required() = throw(
    ArgumentError(
        "`duplicate_check = DuplicateCheck.CERTIFIED` needs Krawczyk certification: run " *
            "`using HomotopyContinuationCertification`.",
    ),
)

# What a duplicate check files monodromy endpoints into: `NoCertifiedSolutions`
# under `DuplicateCheck.HEURISTIC`, an `AbstractCertifiedSolutions` under
# `DuplicateCheck.CERTIFIED`. The two subtypes are disjoint, so the certification
# hooks below have no method for the heuristic check.
abstract type DuplicateCheckStore end

"""
    AbstractCertifiedSolutions

Supertype of the accumulator of certified-distinct solutions that
`duplicate_check = DuplicateCheck.CERTIFIED` files monodromy endpoints into.
`HomotopyContinuationCertification` provides the implementation.
"""
abstract type AbstractCertifiedSolutions <: DuplicateCheckStore end

"""
    AbstractCertifiedCandidate

Supertype of a monodromy endpoint that has been certified but not yet filed into an
[`AbstractCertifiedSolutions`](@ref).
"""
abstract type AbstractCertifiedCandidate end

struct NoCandidate <: AbstractCertifiedCandidate end

# The store of a run under `DuplicateCheck.HEURISTIC`, which files nothing.
struct NoCertifiedSolutions <: DuplicateCheckStore end

"""
    monodromy_certified_solutions(F, p::Vector{ComplexF64}, max_precision::Int,
                                  refine_solution::Bool) -> AbstractCertifiedSolutions

An empty accumulator of certified-distinct solutions of `F` at the parameters `p`,
which are empty for a parameter-free `F`. `max_precision` and `refine_solution` are
the certification options. Hook of `duplicate_check = DuplicateCheck.CERTIFIED`,
implemented by `HomotopyContinuationCertification`.
"""
function monodromy_certified_solutions(
        ::SystemLike, ::Vector{ComplexF64}, ::Int, ::Bool,
    )::AbstractCertifiedSolutions
    return certification_required()
end

"""
    monodromy_certify_candidate(store::AbstractCertifiedSolutions,
                                x::Vector{ComplexF64}, tid::Int) -> AbstractCertifiedCandidate

Certify the endpoint `x` against `store` without filing it. `tid` is the index of the
calling task, at most the count given to [`monodromy_size_caches!`](@ref), so tasks
with distinct indices may call this concurrently.
"""
function monodromy_certify_candidate(
        ::AbstractCertifiedSolutions, ::Vector{ComplexF64}, ::Int,
    )::AbstractCertifiedCandidate
    return certification_required()
end

"""
    monodromy_file_certified!(store::AbstractCertifiedSolutions,
                              candidate::AbstractCertifiedCandidate, index::Int)
        -> Tuple{AddSolutionCode.T, Int}

File `candidate` under `index` and return the verdict with the index of the stored
solution the candidate represents. Called by one task at a time.
"""
function monodromy_file_certified!(
        ::AbstractCertifiedSolutions, ::AbstractCertifiedCandidate, ::Int,
    )::Tuple{AddSolutionCode.T, Int}
    return certification_required()
end

"""
    monodromy_certified_endpoint(store::AbstractCertifiedSolutions,
                                 candidate::AbstractCertifiedCandidate)
        -> @NamedTuple{solution::Vector{ComplexF64}, accuracy::Float64,
                       residual::Float64, condition::Float64}

The endpoint stored for a candidate that filed as `CERTIFIED_DISTINCT`: the midpoint
of its certified enclosure, with the Newton update norm, the residual and the Jacobian
condition estimate measured at that point.
"""
function monodromy_certified_endpoint(
        ::AbstractCertifiedSolutions, ::AbstractCertifiedCandidate,
    )::CertifiedEndpoint
    return certification_required()
end

"""
    monodromy_size_caches!(store::AbstractCertifiedSolutions, ntasks::Int)

Prepare `store` for task indices `1:ntasks`. Called before a threaded solve hands the
indices out, so [`monodromy_certify_candidate`](@ref) needs no lock for them.
"""
function monodromy_size_caches!(::AbstractCertifiedSolutions, ::Int)
    return certification_required()
end

# Drop every stored solution, keeping the caches. Declared with the hooks above for
# the same reason: the certified route has to infer in core alone.
Base.empty!(::AbstractCertifiedSolutions) = certification_required()

always_false(args...) = false

"""
    independent_normal(rng, p::AbstractVector)

Sample a vector where each entry is drawn independently from the complex
normal distribution by calling `randn(rng, ComplexF64)`.

    independent_normal(rng, L::LinearSubspace)

Creates a random linear subspace by calling [`rand_subspace`](@ref).

Usable as the `parameter_sampler` of [`Monodromy`](@ref), whose contract
is `sampler(rng, p)`.
"""
independent_normal(rng::Random.AbstractRNG, p::AbstractVector)::Vector{ComplexF64} =
    randn(rng, ComplexF64, length(p))
independent_normal(
    rng::Random.AbstractRNG, L::LinearSubspace,
)::LinearSubspace{ComplexF64} = convert(
    LinearSubspace{ComplexF64}, rand_subspace(rng, ambient_dim(L); dim = dim(L)),
)

"""
    weighted_normal(rng, p::AbstractVector)

Sample a vector `q` where each entry `q[i]` is drawn from the complex normal
distribution with variance `|p[i]|^2`.

    weighted_normal(rng, L::LinearSubspace)

Sample a linear subspace `A x = a` where the entries of `A` and `a` are drawn
from the complex normal distribution with variances `|B[i,j]|^2` and `|b[i]|^2`,
where `L = {B x = b}`. Unlike [`independent_normal`](@ref), this preserves the
zero structure of `L` (entries where `B`/`b` vanish stay zero), which is
essential for the structured flag subspaces used in [`Regeneration`](@ref) and
[`Decomposition`](@ref).

Usable as the `parameter_sampler` of [`Monodromy`](@ref), whose contract
is `sampler(rng, p)`.
"""
weighted_normal(rng::Random.AbstractRNG, p::AbstractVector)::Vector{ComplexF64} =
    randn(rng, ComplexF64, length(p)) .* abs.(p)
function weighted_normal(
        rng::Random.AbstractRNG, L::LinearSubspace,
    )::LinearSubspace{ComplexF64}
    E = extrinsic(L)
    B, b = E.A, E.b
    A = randn(rng, ComplexF64, size(B)...) .* abs.(B)
    a = randn(rng, ComplexF64, length(b)) .* abs.(b)
    return convert(LinearSubspace{ComplexF64}, LinearSubspace(A, a))
end

#####################
# Monodromy Options #
#####################

"""
    MonodromyOptions(; options...)

Options for [`Monodromy`](@ref). `group_actions` accepts a `Function`,
`Tuple`, `AbstractVector` or [`GroupActions`](@ref), and an empty
`GroupActions()` means none; `reuse_loops` takes a
`ReuseLoops` enum value and `duplicate_check` a `DuplicateCheck` one.
"""
struct MonodromyOptions{D, GA <: GroupActions, CB, PS}
    check_startsolutions::Bool
    group_actions::GA
    # Callback and sampler are user closures on the cold path; the type
    # parameters keep the struct concrete.
    loop_finished_callback::CB
    parameter_sampler::PS
    equivalence_classes::Bool
    # stopping heuristics
    trace_test::Bool
    trace_test_tol::Float64
    # `typemax(Int)` is the no-target sentinel: it never equals a real solution
    # count and never compares `>=` true.
    target_solutions_count::Int
    timeout::Float64
    min_solutions::Int
    max_loops_no_progress::Int
    reuse_loops::ReuseLoops.T
    permutations::Bool
    # deduplication policy
    duplicate_check::DuplicateCheck.T
    certification_max_precision::Int
    certification_refine_solution::Bool
    # unique points options
    distance::D
    triangle_inequality::Bool
    unique_points_atol::Float64
    # `NaN` is not a missing option: the default is `uniqueness_rtol(res)`, which
    # needs the endpoint and so cannot be resolved here.
    unique_points_rtol::Float64
    single_loop_per_start_solution::Bool
end

function MonodromyOptions(;
        check_startsolutions::Bool = true,
        group_action = (),
        group_actions = group_action,
        loop_finished_callback = always_false,
        parameter_sampler = independent_normal,
        equivalence_classes::Bool = true,
        trace_test::Bool = true,
        trace_test_tol::Float64 = 1.0e-6,
        target_solutions_count::Int = typemax(Int),
        timeout::Real = Inf,
        min_solutions::Int = 0,
        max_loops_no_progress::Int = 5,
        reuse_loops::ReuseLoops.T = ReuseLoops.ALL,
        permutations::Bool = false,
        duplicate_check::DuplicateCheck.T = DuplicateCheck.HEURISTIC,
        certification_max_precision::Int = 256,
        certification_refine_solution::Bool = true,
        distance = InfNorm(),
        triangle_inequality::Bool = satisfies_triangle_inequality(distance),
        unique_points_atol::Float64 = 1.0e-14,
        unique_points_rtol::Float64 = NaN,
        single_loop_per_start_solution::Bool = false,
    )
    actions = GroupActions(group_actions)
    # Equivalence classes only make sense with group actions.
    equivalence_classes &= has_actions(actions)
    return MonodromyOptions(
        check_startsolutions,
        actions,
        loop_finished_callback,
        parameter_sampler,
        equivalence_classes,
        trace_test,
        trace_test_tol,
        target_solutions_count,
        Float64(timeout),
        min_solutions,
        max_loops_no_progress,
        reuse_loops,
        permutations,
        duplicate_check,
        certification_max_precision,
        certification_refine_solution,
        distance,
        triangle_inequality,
        unique_points_atol,
        unique_points_rtol,
        single_loop_per_start_solution,
    )
end

# A loop returns to the base parameters, where the solutions are regular, so this
# route runs no endgame. Fixed rather than exposed: there is nothing to tune.
const MONODROMY_ENDGAME = EndgameOptions(; endgame_start = 0.0)

"""
    Monodromy([options]; variables, parameters, coords, catch_interrupt, warning, options...)

Find solutions of `F(x; p)` by tracking loops in the parameter space of `F`.

Pass start data positionally: `solve(F, sols, p, Monodromy())` bases the loops at
the parameters `p`, and `solve(F, sols, L, Monodromy())` intersects with a
[`LinearSubspace`](@ref). With no start data, `solve(F, Monodromy())` computes a
start pair itself, which needs the parameters to occur linearly in `F`.

A parameter-free system has no parameter space to loop in. To compute a witness
set of one of its components by monodromy, pass this algorithm as the `solver` of
[`Witness`](@ref).

`variables` and `parameters` split the symbols of a polynomial `F`, exactly as
they do in [`System`](@ref); they are ignored when `F` is already a `System`.

Accepts every [`MonodromyOptions`](@ref) keyword, or a pre-built `options` object.
There is no `endgame_options`: this route runs no endgame.
"""
struct Monodromy{
        MO <: MonodromyOptions, V <: AbstractVector, P <: AbstractVector,
    } <: AbstractAlgorithm
    common::CommonOptions
    options::MO
    # Empty means "take them from the system".
    variables::V
    parameters::P
    coords::SubspaceCoords.T
    catch_interrupt::Bool
    warning::Bool
end

function Monodromy(;
        variables::AbstractVector = Expression[],
        parameters::AbstractVector = Expression[],
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        catch_interrupt::Bool = true,
        warning::Bool = true,
        tracker_options::TrackerOptions = TrackerOptions(),
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
        options...,
    )
    return Monodromy(
        MonodromyOptions(; options...);
        variables, parameters, coords, catch_interrupt, warning, tracker_options,
        seed, show_progress,
    )
end

function Monodromy(
        options::MonodromyOptions;
        variables::AbstractVector = Expression[],
        parameters::AbstractVector = Expression[],
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        catch_interrupt::Bool = true,
        warning::Bool = true,
        tracker_options::TrackerOptions = TrackerOptions(),
        seed::UInt32 = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
    )
    return Monodromy(
        CommonOptions(tracker_options, MONODROMY_ENDGAME, seed, show_progress),
        options, variables, parameters, coords, catch_interrupt, warning,
    )
end

with_common(alg::Monodromy, common::CommonOptions) = Monodromy(
    common, alg.options, alg.variables, alg.parameters, alg.coords,
    alg.catch_interrupt, alg.warning,
)
reseed(alg::Monodromy, seed::UInt32) = with_common(alg, with_seed(alg.common, seed))
without_progress(alg::Monodromy) = with_common(alg, without_progress(alg.common))

# The polynomial input forms need the variable/parameter split, which the shared
# `as_system` cannot know. Unannotated on purpose: an annotation would assert the
# UnionAll and lose the concrete `System` parameters.
monodromy_system(F::SystemLike, ::Monodromy) = F
monodromy_system(F::AbstractVector{<:MP.AbstractPolynomialLike}, alg::Monodromy) =
    System(F; variables = alg.variables, parameters = alg.parameters)
monodromy_system(f::MP.AbstractPolynomialLike, alg::Monodromy) =
    monodromy_system([f], alg)
