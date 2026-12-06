update_progress!(
    ::NoProgress, stats::MonodromyStatistics, queued::Int, solutions::Int, finish::Bool,
) = nothing
function update_progress!(
        progress::ProgressSpinner,
        stats::MonodromyStatistics,
        queued::Int,
        solutions::Int,
        finish::Bool,
    )
    if finish
        ProgressMeter.update!(progress, solutions)
        showvalues = make_showvalues(stats, queued, solutions)
        ProgressMeter.finish!(progress; showvalues = showvalues)
    else
        # ProgressMeter exposes these forwarded properties as `Float64` at
        # runtime, but their inferred contracts are `Float64` and `Real`.
        # Narrow them here so this optional UI branch does not introduce
        # arithmetic dispatch into monodromy's compiler graph.
        tlast = progress.tlast::Float64
        dt = progress.dt::Float64
        time() > tlast + dt || return nothing
        showvalues = make_showvalues(stats, queued, solutions)
        ProgressMeter.update!(progress, solutions; showvalues = showvalues)
    end
    return nothing
end

"""
    generation_stop(MS, results)

Why the run stops before drawing another loop generation, or
`MonodromyCode.IN_PROGRESS` to continue. The checks run in one order on every
executor: callback, conclusive trace, target count, heuristic, single loop.
"""
function generation_stop(
        MS::MonodromySolver, results::Vector{PathResult},
    )::MonodromyCode.T
    opts = MS.options
    n = length(results)
    opts.loop_finished_callback(results) && return MonodromyCode.TERMINATED_CALLBACK
    opts.trace_test && trace_conclusive(MS) &&
        trace_colinearity(MS) < opts.trace_test_tol && return MonodromyCode.SUCCESS
    n >= opts.target_solutions_count && return MonodromyCode.SUCCESS
    opts.target_solutions_count == typemax(Int) && n >= opts.min_solutions &&
        loops_no_change(MS.statistics, n) >= opts.max_loops_no_progress &&
        return MonodromyCode.HEURISTIC_STOP
    nloops(MS) > 0 && opts.single_loop_per_start_solution && return MonodromyCode.SUCCESS
    return MonodromyCode.IN_PROGRESS
end

# Whether a job around loop `loop_id` sums trace columns: only on the newest loop
# of a subspace run.
collects_trace(::MonodromySolver{Vector{ComplexF64}}, ::Int)::Bool = false
collects_trace(MS::MonodromySolver{LinearSubspace{ComplexF64}}, loop_id::Int)::Bool =
    MS.options.trace_test && nloops(MS) == loop_id

monodromy_job(
    MS::MonodromySolver, id::Int, loop_id::Int, results::Vector{PathResult},
) = MonodromyJob(
    id, loop_id, loop(MS, loop_id), results[id], collects_trace(MS, loop_id),
)

"""
    admit!(MS, ws, results, jobs, r::MonodromyJobResult, rng)

File one tracked loop: fold its trace columns, deduplicate and store its
endpoint, record the permutation, and queue the new solution on its loop and on
the loops `reuse_loops` selects. `ws` is an idle worker state that validates a
new endpoint. Every executor admits in job order.
"""
function admit!(
        MS::MonodromySolver{P}, ws::MonodromyWorkerState{P}, results::Vector{PathResult},
        jobs::Vector{MonodromyJob{P}}, r::MonodromyJobResult,
        rng::Random.MersenneTwister,
    )::Nothing where {P}
    opts = MS.options
    stats = MS.statistics
    # Independent of success: the trace sums over the first two segments, which
    # can land while a later one fails.
    if !isempty(r.trace)
        accumulate_trace!(MS, r.trace)
    elseif collects_trace(MS, r.loop_id)
        count_trace_dropped!(MS)
    end

    res = r.result
    if !is_success(res) || res.singular
        loop_failed!(stats)
        opts.permutations && add_permutation!(stats, r.loop_id, r.id, 0)
        return nothing
    end
    loop_tracked!(stats)

    candidate = certify_candidate(MS, res)
    # An interrupt lands before or after this block, never between the stored
    # endpoint, its result and its permutation entry.
    got_added = disable_sigint() do
        slot, added, accepted = add_tracked_result!(
            MS, ws, res, length(results) + 1, candidate,
        )
        added && push!(results, accepted)
        opts.permutations && add_permutation!(stats, r.loop_id, r.id, slot)
        added
    end
    got_added || return nothing
    id = length(results)

    opts.single_loop_per_start_solution ||
        push!(jobs, monodromy_job(MS, id, r.loop_id, results))
    if opts.reuse_loops == ReuseLoops.ALL
        for k in 1:nloops(MS)
            k != r.loop_id || continue
            push!(jobs, monodromy_job(MS, id, k, results))
        end
    elseif opts.reuse_loops == ReuseLoops.RANDOM && nloops(MS) >= 2
        k = rand(rng, 2:nloops(MS))
        if k <= r.loop_id
            k -= 1
        end
        push!(jobs, monodromy_job(MS, id, k, results))
    end
    if opens_second_loop(MS)
        add_loop!(MS, rng, results)
        for i in eachindex(results)
            push!(jobs, monodromy_job(MS, i, nloops(MS), results))
        end
    end
    return nothing
end

# Generation 1 tracks a chain on its one loop: each new solution queues the next
# job. The first new solution it admits therefore opens a second loop for every
# known solution, so that two chains run side by side. A subspace run keeps one
# loop per generation, which its trace test sums over.
opens_second_loop(MS::MonodromySolver{Vector{ComplexF64}})::Bool =
    nloops(MS) == 1 && !MS.options.single_loop_per_start_solution
opens_second_loop(::MonodromySolver{LinearSubspace{ComplexF64}})::Bool = false

path_worker(work::LoopWork) = work.builder()

function (::LoopWork)(
        ws::MonodromyWorkerState{P}, job::MonodromyJob{P},
    )::MonodromyJobResult where {P}
    sink = TraceColumns()
    res = track_loop!(
        ws, job.loop, job.x, job.ω, job.μ, job.extended_precision,
        job.collect_trace, sink,
    )
    return MonodromyJobResult(job.id, job.loop_id, res, sink.columns)
end

"""
    LoopAdmission

The `admit` of a monodromy generation's [`map_queue!`](@ref): it runs
[`admit!`](@ref) on each tracked loop in job order and stops the generation at
the target count or the timeout, recording which in `code`.
"""
mutable struct LoopAdmission{P, S <: MonodromySolver{P}, PR}
    const MS::S
    const results::Vector{PathResult}
    const jobs::Vector{MonodromyJob{P}}
    const rng::Random.MersenneTwister
    const t₀::Float64
    const progress::PR
    code::MonodromyCode.T
end

function (a::LoopAdmission{P})(
        ws::MonodromyWorkerState{P}, k::Int, r::MonodromyJobResult,
    )::Bool where {P}
    MS = a.MS
    opts = MS.options
    admit!(MS, ws, a.results, a.jobs, r, a.rng)
    update_progress!(
        a.progress, MS.statistics, length(a.jobs) - k, length(a.results), false,
    )
    # With permutations the generation runs to its end, so that every loop
    # records a full permutation.
    if length(a.results) >= opts.target_solutions_count && !opts.permutations
        a.code = MonodromyCode.SUCCESS
    elseif time() - a.t₀ > opts.timeout
        a.code = MonodromyCode.TIMEOUT
    end
    return a.code != MonodromyCode.IN_PROGRESS
end

"""
    with_loop_trackers(f, exec, work::LoopWork)

Run `f(trackers)` on what tracks the loops of one monodromy run: the executor
itself for `Serial` and `Threaded`, which track on the solver's pool. The
Distributed extension builds one pool per process from `work` for the run
instead, so that no generation rebuilds a worker state.
"""
with_loop_trackers(f::F, exec::Union{Serial, Threaded}, ::LoopWork) where {F} = f(exec)

# The Distributed extension adds the method for its executor.
function with_loop_trackers(f, exec::DistributedExecutor, work)
    Base.@nospecialize f exec work
    return distributed_ext_missing()
end

"""
    run_generations!(trackers, MS, results, seed, progress)

The monodromy loop: draw a loop generation, queue every known solution on it,
and run the growing queue through [`map_queue!`](@ref) until
[`generation_stop`](@ref) ends the run. Results are admitted in job order on one
random stream, so the draws, the filing order and the stop do not depend on the
executor.
"""
function run_generations!(
        trackers::T, MS::MonodromySolver{P}, results::Vector{PathResult}, seed::UInt32,
        # `NoProgress()` when quiet; `update_progress!` dispatches, so specializing
        # here keeps both cases concrete.
        progress::PR,
    )::MonodromyCode.T where {T, P, PR}
    rng = Random.MersenneTwister(seed)
    jobs = MonodromyJob{P}[]
    t₀ = time()
    retcode = MonodromyCode.IN_PROGRESS
    while retcode == MonodromyCode.IN_PROGRESS
        loop_finished!(MS.statistics, length(results))
        retcode = generation_stop(MS, results)
        retcode == MonodromyCode.IN_PROGRESS || break

        add_loop!(MS, rng, results)
        reset_trace!(MS)
        empty!(jobs)
        for i in eachindex(results)
            push!(jobs, monodromy_job(MS, i, nloops(MS), results))
        end
        admission = LoopAdmission(
            MS, results, jobs, rng, t₀, progress, MonodromyCode.IN_PROGRESS,
        )
        map_queue!(trackers, MS.pool, MS.work, jobs, admission)
        retcode = admission.code
    end
    update_progress!(progress, MS.statistics, 0, length(results), true)
    return retcode
end

################
## Entrypoint ##
################

# One run of `alg` from `X` at `p`. `seed` is passed apart from `alg` because a
# stage that nests `alg` draws a fresh seed for every run.
function monodromy_solve!(
        MS::MonodromySolver{P},
        X::AbstractVector{<:AbstractVector},
        p::P,
        alg::Monodromy,
        seed::UInt32,
        executor::E,
    )::MonodromyResult{P, P} where {P, E <: AbstractExecutor}
    algorithm_show_progress(alg) && return monodromy_with_progress!(
        MS, X, p, seed, executor, alg.catch_interrupt, alg.warning,
    )
    return monodromy_without_progress!(
        MS, X, p, seed, executor, alg.catch_interrupt, alg.warning,
    )
end


function make_monodromy_progress(MS::MonodromySolver)::ProgressSpinner
    desc = if MS.options.equivalence_classes
        "Solutions (modulo group action) found:"
    else
        "Solutions found:"
    end
    return make_progress_spinner(desc, 0.4, false)
end

@noinline function monodromy_without_progress!(
        MS::MonodromySolver{P}, X, p::P, seed::UInt32,
        executor::E, catch_interrupt::Bool, warning::Bool,
    )::MonodromyResult{P, P} where {P, E <: AbstractExecutor}
    return monodromy_solve_body!(
        MS, X, p, seed, NoProgress(), executor, catch_interrupt, warning,
    )
end

@noinline function monodromy_with_progress!(
        MS::MonodromySolver{P}, X, p::P, seed::UInt32,
        executor::E, catch_interrupt::Bool, warning::Bool,
    )::MonodromyResult{P, P} where {P, E <: AbstractExecutor}
    return monodromy_solve_body!(
        MS, X, p, seed, make_monodromy_progress(MS), executor,
        catch_interrupt, warning,
    )
end


function run_monodromy_loop!(
        exec::E, MS::MonodromySolver, results::Vector{PathResult}, seed::UInt32,
        progress::PR,
    )::MonodromyCode.T where {E <: AbstractExecutor, PR}
    return with_loop_trackers(exec, MS.work) do trackers
        run_generations!(trackers, MS, results, seed, progress)
    end
end

function monodromy_solve_body!(
        MS::MonodromySolver{P},
        X::AbstractVector{<:AbstractVector},
        p::P,
        seed::UInt32,
        progress,
        executor::E,
        catch_interrupt::Bool,
        warning::Bool,
    )::MonodromyResult{P, P} where {P, E <: AbstractExecutor}
    MS.statistics = MonodromyStatistics()
    empty!(MS.unique_points)
    reset_certified!(MS)
    reset_trace!(MS)
    reset_loops!(MS)
    results = check_start_solutions!(MS, X)
    if isempty(results)
        if warning
            @warn "None of the provided solutions is a valid start solution (Newton's method did not converge)."
        end
        retcode = MonodromyCode.INVALID_STARTVALUE
    else
        try
            retcode = run_monodromy_loop!(executor, MS, results, seed, progress)
        catch e
            if !catch_interrupt || !(
                    isa(e, InterruptException) ||
                        (isa(e, TaskFailedException) && isa(e.task.exception, InterruptException))
                )
                rethrow(e)
            end
            retcode = MonodromyCode.INTERRUPTED
        end
    end

    traced = p isa LinearSubspace && trace_conclusive(MS)
    return MonodromyResult(
        retcode,
        results,
        p,
        MS.loops,
        MS.statistics,
        MS.options.equivalence_classes,
        MS.options.duplicate_check,
        seed,
        traced,
        traced ? trace_colinearity(MS) : 0.0,
    )
end

@noinline function monodromy_start_pair(G, rng::Random.AbstractRNG)
    start_pair = find_start_pair(G; rng = rng)
    start_pair.found || error(
        "Cannot compute a start pair (x, p) using `find_start_pair(F)`." *
            " You need to explicitly pass a start pair.",
    )
    return start_pair
end

"""
    solve(F, alg::Monodromy, exec = Threaded())
    solve(F, sols, p, alg::Monodromy, exec = Threaded())
    solve(F, sols, L::LinearSubspace, alg::Monodromy, exec = Threaded())

Solve a polynomial system `F(x; p)` with specified parameters and initial
solutions `sols` by monodromy techniques. This makes loops in the parameter
space of `F` to find new solutions. If the parameters occur only *linearly* in
`F`, a start pair `(x₀, p₀)` can be computed automatically; in this case `sols`
and `p` can be omitted and the generated parameters can be obtained with
[`base_point`](@ref) from the [`MonodromyResult`](@ref).

Polynomial input `F` becomes `System(F)`, which has no parameters; split the
symbols with `System(F; variables, parameters)` to loop in a parameter space.

With a [`LinearSubspace`](@ref) in place of `p` the system `[F(x); L(x)] = 0` is
solved instead. To start from neither `sols` nor `L`, compute a witness set with
`Witness(Monodromy(); dim)`. See also
[`with_linear_subspace_homotopy`](@ref) for the `coords` option.

`exec` is [`Serial`](@ref), [`Threaded`](@ref) or [`DistributedExecutor`](@ref).
Only the loop tracking is handed out; loop generation, deduplication and the
trace test always run in the calling process. [`Threaded`](@ref) is the default
and the faster of the two on one machine, since a loop costs about as much to
hand to another process as to track.

See [`Monodromy`](@ref) for the options.
"""
function solve(
        F::CloneableSystem,
        alg::Monodromy,
        exec::E = Threaded(),
    )::ParameterMonodromyResult where {E <: AbstractExecutor}
    G = monodromy_system(F)
    # A tagged stream: `monodromy_solve!` seeds loop generation from `seed`
    # directly, so the setup draws here must stay uncorrelated with it.
    rng = tagged_rng(algorithm_seed(alg), 0x0000_0001)
    start_pair = monodromy_start_pair(G, rng)
    is_parameterized(start_pair) || throw(
        ArgumentError(
            "The system has no parameters, so there is no parameter space to " *
                "track loops in. To compute a witness set of a component by " *
                "monodromy, use `Witness(Monodromy(); dim)`.",
        ),
    )
    return monodromy_parameters(G, [start_pair.x], start_pair.p, alg, exec, rng)
end

function solve(
        F::CloneableSystem,
        sols::SolutionsLike,
        p::AbstractVector{<:Number},
        alg::Monodromy,
        exec::E = Threaded(),
    )::MonodromyResult where {E <: AbstractExecutor}
    G = monodromy_system(F)
    return monodromy_parameters(
        G, monodromy_starts(sols), p, alg, exec,
        tagged_rng(algorithm_seed(alg), 0x0000_0001),
    )
end

function solve(
        F::CloneableSystem,
        sols::SolutionsLike,
        L::LinearSubspace,
        alg::Monodromy,
        exec::E = Threaded(),
    )::MonodromyResult where {E <: AbstractExecutor}
    G = monodromy_system(F)
    return monodromy_subspace(
        G, monodromy_starts(sols), L, alg, exec,
        tagged_rng(algorithm_seed(alg), 0x0000_0001),
    )
end

# A single solution is accepted as itself, not as a list of coordinates.
monodromy_starts(sols::AbstractVector{<:Number})::Vector{Vector{ComplexF64}} =
    [Vector{ComplexF64}(ComplexF64.(sols))]
monodromy_starts(sols::StartsLike)::Vector{Vector{ComplexF64}} = start_points(sols)

"""
    solve(F::System, R::MonodromyResult, p_target, alg = Continuation(), exec = Threaded())

Track the solutions of the monodromy result `R` from its parameters to `p_target`
via a parameter homotopy. `R` supplies both the start solutions and the start
parameters, so only the target end is given.
"""
function solve(
        F::CloneableSystem, R::MonodromyResult, p_target::AbstractVector{<:Number},
        alg::Continuation = Continuation(), exec::E = Threaded(),
    )::Result where {E <: AbstractExecutor}
    return solve(F, solutions(R), Vector(base_point(R)), p_target, alg, exec)
end

function solve(
        F::CloneableSystem, R::MonodromyResult, p_target::AbstractVector{<:Number},
        exec::E,
    )::Result where {E <: AbstractExecutor}
    return solve(F, R, p_target, Continuation(), exec)
end

function monodromy_parameters(
        F::SystemLike, S::AbstractVector{<:AbstractVector}, p, alg::Monodromy,
        exec::E, rng::Random.AbstractRNG,
    )::ParameterMonodromyResult where {E <: AbstractExecutor}
    cp = convert(Vector{ComplexF64}, p)
    return with_monodromy_solver(
        F, cp, alg.options, algorithm_tracker_options(alg), rng, S,
    ) do MS
        monodromy_solve!(MS, S, cp, alg, algorithm_seed(alg), exec)
    end
end

function monodromy_subspace(
        F::SystemLike, S::AbstractVector{<:AbstractVector}, L, alg::Monodromy,
        exec::E, rng::Random.AbstractRNG,
    )::SubspaceMonodromyResult where {E <: AbstractExecutor}
    cp = convert(LinearSubspace{ComplexF64}, L)
    return with_monodromy_solver(
        F, cp, alg.options, algorithm_tracker_options(alg),
        alg.coords, rng, S,
    ) do MS
        mH, nH = MS.pool.states[1].homotopy_size
        mH < nH && throw(
            ArgumentError(
                "The homotopy for the subspace intersection is underdetermined " *
                    "($mH equations for $nH unknowns). The subspace has dimension " *
                    "$(dim(cp)), so the component dimension it implies is likely " *
                    "overstated for this system.",
            ),
        )
        monodromy_solve!(MS, S, cp, alg, algorithm_seed(alg), exec)
    end
end

## ── verify_solution_completeness ─────────────────────────────────────────────
