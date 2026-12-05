## Algorithm structs: what to compute and how, one per route family.
#
# Two rules split the option surface. The executor carries where the work runs
# (`ntasks`, `pids`, `tasks_per_process`, `batch_size`) and nothing else. The
# algorithm carries everything else, reporting included, so `solve` takes no
# keyword arguments and no keyword list is re-declared per route.

"""
    AbstractAlgorithm

Supertype of the algorithms [`solve`](@ref) dispatches on, and of
[`TraceTest`](@ref), which [`verify_solution_completeness`](@ref) runs. Every subtype accepts
the keywords `tracker_options`, `seed` and `show_progress` alongside its own, and
every subtype except [`Monodromy`](@ref), which fixes its endgame, accepts
`endgame_options`. They are stored as its [`CommonOptions`](@ref).
"""
abstract type AbstractAlgorithm end

"""
    CommonOptions(tracker_options, endgame_options, seed, show_progress)

The settings every algorithm carries, each set through the keyword of the same
name on the algorithm's constructor:

* `tracker_options = TrackerOptions()`: the [`TrackerOptions`](@ref) of every
  path the algorithm tracks.
* `endgame_options = EndgameOptions()`: the [`EndgameOptions`](@ref) of every
  path the algorithm tracks. An algorithm with a different default states it.
* `seed = rand(RandomDevice(), UInt32)`: the `UInt32` every random choice of the
  algorithm descends from, so the same seed reproduces the same run regardless of
  the state of the global random number generator.
* `show_progress = true`: whether to draw a progress bar. An algorithm with a
  different default states it.
"""
struct CommonOptions
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    seed::UInt32
    show_progress::Bool
end

"""
    EquationInput

Equations a route accepts in place of a [`System`](@ref): a vector of
polynomials or of [`Expression`](@ref)s, or a single one.
"""
const EquationInput = Union{
    AbstractVector{<:MP.AbstractPolynomialLike}, MP.AbstractPolynomialLike,
    AbstractVector{Expression}, Expression,
}

# The one normalizer of system input. Equation input reaches every route
# through it, by the generic methods in `solve.jl`; a route that needs a `System`
# calls it on a composition or a fixed-parameter system. The identity method is
# unannotated on purpose: `::System` would assert the UnionAll and lose the
# concrete parameters that `WitnessSet{S}` return types depend on.
as_system(F::System) = F
as_system(F::AbstractVector{<:MP.AbstractPolynomialLike}) = System(collect(F))
as_system(f::MP.AbstractPolynomialLike) = System([f])
as_system(F::AbstractVector{Expression})::System = System(collect(Expression, F))
as_system(f::Expression)::System = System([f])
as_system(C::CompositionSystem)::System = System(C)
as_system(F::FixedParameterSystem)::System =
    fix_parameters(as_system(F.system), F.parameters)

algorithm_tracker_options(alg::AbstractAlgorithm)::TrackerOptions = alg.common.tracker_options
algorithm_endgame_options(alg::AbstractAlgorithm)::EndgameOptions = alg.common.endgame_options
algorithm_seed(alg::AbstractAlgorithm)::UInt32 = alg.common.seed
algorithm_show_progress(alg::AbstractAlgorithm)::Bool = alg.common.show_progress

"""
    seed(alg::AbstractAlgorithm) -> UInt32

The seed every random choice of `alg` descends from, so the same seed reproduces
the same run regardless of the state of the global random number generator.
"""
seed(alg::AbstractAlgorithm)::UInt32 = alg.common.seed

with_seed(o::CommonOptions, seed::UInt32)::CommonOptions =
    CommonOptions(o.tracker_options, o.endgame_options, seed, o.show_progress)

# Routes that track nothing (`npaths`) or track lazily
# (`result_iterator`) have no progress to report, so they silence the algorithm
# they were handed rather than rejecting one that asks for a bar.
without_progress(o::CommonOptions)::CommonOptions =
    CommonOptions(o.tracker_options, o.endgame_options, o.seed, false)

# ── Early stop ──────────────────────────────────────────────────────────────

"""
    EarlyStop

A callback deciding whether to stop a solve once a path has succeeded. Wrapped so
the algorithm carrying it stays a single concrete type whatever the callback is.
"""
const EarlyStop = FunctionWrapper{Bool, Tuple{PathResult}}

never_stop(::PathResult)::Bool = false

to_early_stop(f::EarlyStop)::EarlyStop = f
to_early_stop(f)::EarlyStop = EarlyStop(f)

# `false` for every path, so a solve with no callback runs every start solution.
const NEVER_STOP = EarlyStop(never_stop)

"""
    early_stop_callback(alg) -> EarlyStop

The early-stop callback of a tracking algorithm, set by its `early_stop_callback`
keyword. It is called with each successful [`PathResult`](@ref) and returns `true`
to stop. Paths already running still finish, so which extra results appear is not
reproducible under [`Threaded`](@ref) or [`DistributedExecutor`](@ref).
Algorithms that track no paths of their own report a callback that stops nothing.
"""
early_stop_callback(alg::AbstractAlgorithm)::EarlyStop = NEVER_STOP

# ── Excess-solution tolerance ───────────────────────────────────────────────

"""
    excess_residual_tol(alg) -> Float64

The bound on `‖F(x)‖∞` at which an endpoint that solves only the squared-up
system is still reported as a solution, set by the `excess_residual_tol` keyword
of [`TotalDegree`](@ref) and [`Polyhedral`](@ref). For an overdetermined system an
endpoint solving the squared-up system but not the original one is otherwise
reported as an excess solution; a positive bound keeps it, which is what a system
consistent only up to a measurement error needs. The bound is read on the
equations [`evaluate`](@ref) gives rather than on the squared-up system the
[`residual`](@ref) of a [`PathResult`](@ref) is measured on; divide by
[`equation_scales`](@ref) to state it in the units of a system whose coefficients
were normalized. `0.0` for a strict check, and for every algorithm that does not
square a system up.
"""
excess_residual_tol(::AbstractAlgorithm)::Float64 = 0.0

function checked_excess_residual_tol(tol::Real)::Float64
    check_option(tol >= 0, :excess_residual_tol, tol, "non-negative")
    return tol
end

# ── Continuation: the homotopy is already determined by the arguments ────────

"""
    Continuation(; coords, early_stop_callback, options...)

Track given start solutions along the homotopy the remaining arguments determine:
a parameter homotopy, a subspace homotopy, a start/target system pair, or a
homotopy supplied directly. Nothing is constructed, unlike [`TotalDegree`](@ref)
and [`Polyhedral`](@ref).

## Options

* `coords = SubspaceCoords.AUTO`: the [`SubspaceCoords`](@ref) to track subspace
  endpoints in; `AUTO` picks intrinsic when `dim(L_start) <= codim(L_start)`. A
  route without a subspace throws an `ArgumentError` for any other value.
* `early_stop_callback`: see [`early_stop_callback`](@ref). Stops nothing by
  default.
* `options...`: the [`CommonOptions`](@ref) keywords.
"""
struct Continuation <: AbstractAlgorithm
    common::CommonOptions
    coords::SubspaceCoords.T
    early_stop::EarlyStop
end

Continuation(;
    coords::SubspaceCoords.T = SubspaceCoords.AUTO,
    early_stop_callback = never_stop,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
    seed::UInt32 = rand(Random.RandomDevice(), UInt32),
    show_progress::Bool = true,
) = Continuation(
    CommonOptions(tracker_options, endgame_options, seed, show_progress),
    coords,
    to_early_stop(early_stop_callback),
)

early_stop_callback(alg::Continuation)::EarlyStop = alg.early_stop

without_progress(alg::Continuation)::Continuation =
    Continuation(without_progress(alg.common), alg.coords, alg.early_stop)

# A route whose homotopy has no subspace cannot honour a coordinate choice, so it
# rejects one rather than drop it.
function check_no_subspace_coords(coords::SubspaceCoords.T, route::String)::Nothing
    coords == SubspaceCoords.AUTO || throw(
        ArgumentError(
            "$route tracks no linear subspace, so `coords = $coords` has nothing to " *
                "choose; leave it at `SubspaceCoords.AUTO`.",
        ),
    )
    return nothing
end

# ── Sweep: one homotopy retargeted over many targets ────────────────────────

"""
    Sweep(; transform_result, transform_parameters, coords, options...)

Track given start solutions to every target in a vector of targets, retargeting a
single homotopy per target, and return one entry per target.

## Options

* `transform_result = tuple`: `transform_result(result, target)` builds each entry.
* `transform_parameters = identity`: `transform_parameters(target)` maps each
  element of the target vector to the actual target, so the vector may hold
  indices or other metadata.
* `coords = SubspaceCoords.AUTO`: as for [`Continuation`](@ref); a parameter
  sweep throws an `ArgumentError` for any other value.
* `options...`: the [`CommonOptions`](@ref) keywords.

The transforms exist so a long sweep need not retain every [`Result`](@ref).

The result is always the vector of per-target entries; `reduce(vcat, entries)`
concatenates array-valued ones.
"""
struct Sweep{TR, TP} <: AbstractAlgorithm
    common::CommonOptions
    coords::SubspaceCoords.T
    transform_result::TR
    transform_parameters::TP
end

Sweep(;
    transform_result = tuple,
    transform_parameters = identity,
    coords::SubspaceCoords.T = SubspaceCoords.AUTO,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
    seed::UInt32 = rand(Random.RandomDevice(), UInt32),
    show_progress::Bool = true,
) = Sweep(
    CommonOptions(tracker_options, endgame_options, seed, show_progress),
    coords, transform_result, transform_parameters,
)
