abstract type AbstractAlgorithm end

"""
    RunSettings(; executor = ThreadedExecutor(), seed = rand(RandomDevice(), UInt32),
                show_progress = true)

The settings of one run, which every verb that tracks paths takes as its keywords
`executor`, `seed` and `show_progress`: the [`AbstractExecutor`](@ref) the paths
are tracked on, the seed every random choice of the run descends from, and whether
progress is shown. A seed is an integer in `0:typemax(UInt32)`; the same seed
reproduces the same run on every executor, whatever the state of the global random
number generator.

An algorithm defined in another package implements
`solve(problem, alg, run::RunSettings)` and reads the settings with
[`executor`](@ref), [`seed`](@ref) and [`show_progress`](@ref).
"""
struct RunSettings{E <: AbstractExecutor}
    executor::E
    seed::UInt32
    show_progress::Bool
end

function RunSettings(;
        executor::AbstractExecutor = ThreadedExecutor(),
        seed::Integer = rand(Random.RandomDevice(), UInt32),
        show_progress::Bool = true,
    )::RunSettings
    check_option(0 <= seed <= typemax(UInt32), :seed, seed, "in 0:typemax(UInt32)")
    return RunSettings(executor, UInt32(seed), show_progress)
end

"""
    executor(run::RunSettings) -> AbstractExecutor

The executor of a run.
"""
executor(run::RunSettings) = run.executor

"""
    show_progress(run::RunSettings) -> Bool

Whether a run shows progress.
"""
show_progress(run::RunSettings)::Bool = run.show_progress

with_seed(run::RunSettings{E}, seed::UInt32) where {E} =
    RunSettings{E}(run.executor, seed, run.show_progress)

# A stage runs on the caller's executor, quietly under the caller's display.
without_progress(run::RunSettings{E}) where {E} =
    RunSettings{E}(run.executor, run.seed, false)

nested_run(run::RunSettings{E}, seed::UInt32) where {E} =
    RunSettings{E}(run.executor, seed, false)

struct CommonOptions
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

# Unannotated: `::System` would assert the UnionAll and lose the concrete parameters
# that `WitnessSet{S}` return types depend on.
as_system(F::System) = F
as_system(C::CompositionSystem)::System = System(C)
as_system(F::FixedParameterSystem)::System =
    fix_parameters(as_system(F.system), F.parameters)

algorithm_tracker_options(alg::AbstractAlgorithm)::TrackerOptions = alg.common.tracker_options
algorithm_endgame_options(alg::AbstractAlgorithm)::EndgameOptions = alg.common.endgame_options

"""
    seed(run::RunSettings) -> UInt32

The seed every random choice of a run descends from.
"""
seed(run::RunSettings)::UInt32 = run.seed

# Wrapped so the algorithm stays one concrete type whatever the callback is.
const EarlyStop = FunctionWrapper{Bool, Tuple{PathResult}}

never_stop(::PathResult)::Bool = false

const NEVER_STOP = EarlyStop(never_stop)

to_early_stop(f::EarlyStop)::EarlyStop = f
to_early_stop(::typeof(never_stop))::EarlyStop = NEVER_STOP
to_early_stop(f)::EarlyStop = EarlyStop(f)

function Base.show(io::IO, alg::AbstractAlgorithm)
    print(io, nameof(typeof(alg)), "()")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", alg::AbstractAlgorithm)
    print(io, nameof(typeof(alg)))
    show_fields(io, alg)
    return nothing
end

show_fields(io::IO, x::T) where {T} =
    foreach(name -> show_field(io, name, getfield(x, name)), fieldnames(T))

function show_field(io::IO, name::Symbol, x)::Nothing
    print(io, "\n • ", name, " → ")
    show(io, x)
    return nothing
end

# Option bundles are listed in place, one line per option.
show_field(io::IO, ::Symbol, x::CommonOptions)::Nothing = show_fields(io, x)

function show_field(io::IO, name::Symbol, f::EarlyStop)::Nothing
    print(io, "\n • ", name, " → ", f === NEVER_STOP ? "never" : "callback")
    return nothing
end

# Paths already running still finish, so which extra results appear is not
# reproducible under `ThreadedExecutor` or `DistributedExecutor`.
early_stop_callback(alg::AbstractAlgorithm)::EarlyStop = NEVER_STOP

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
* `early_stop_callback`: called with each successful [`PathResult`](@ref); returning
  `true` stops the run. Stops nothing by default.
* `options...`: the keywords `tracker_options` and `endgame_options`.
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
) = Continuation(
    CommonOptions(tracker_options, endgame_options),
    coords,
    to_early_stop(early_stop_callback),
)

early_stop_callback(alg::Continuation)::EarlyStop = alg.early_stop

function check_no_subspace_coords(coords::SubspaceCoords.T, route::String)::Nothing
    coords == SubspaceCoords.AUTO || throw(
        ArgumentError(
            "$route tracks no linear subspace, so `coords = $coords` has nothing to " *
                "choose; leave it at `SubspaceCoords.AUTO`.",
        ),
    )
    return nothing
end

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
* `options...`: the keywords `tracker_options` and `endgame_options`.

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
) = Sweep(
    CommonOptions(tracker_options, endgame_options),
    coords, transform_result, transform_parameters,
)
