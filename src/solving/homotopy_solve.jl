## Tracking along a homotopy the caller supplies: the straight line between two
## parameter-free systems, or an explicit homotopy object. Both fill the ordinary
## `SolveCache`, so every `solve!` method applies unchanged.

# ── solve(G, F, starts) ────────────────────────────────────────────────────

function check_start_target(G::CloneableSystem, F::CloneableSystem)::Nothing
    check_parameter_free(G, "`solve(G, F, starts)`")
    check_parameter_free(F, "`solve(G, F, starts)`")
    size(G) == size(F) || throw(
        ArgumentError(
            "the start system has size $(size(G)), but the target system has size " *
                "$(size(F)); a homotopy needs both to agree.",
        ),
    )
    is_homogeneous(G) == is_homogeneous(F) || throw(
        ArgumentError(
            "the target system is $(is_homogeneous(F) ? "" : "not ")homogeneous and " *
                "the start system is $(is_homogeneous(G) ? "" : "not ")homogeneous; a " *
                "homotopy between them would be tracked in the wrong coordinates.",
        ),
    )
    if is_homogeneous(F)
        check_projective_determined(F, "`solve(G, F, starts)`")
    else
        check_square_or_overdetermined(F)
    end
    return nothing
end

function check_start_length(points::Vector{Vector{ComplexF64}}, n::Int)::Nothing
    for x in points
        length(x) == n || throw(
            ArgumentError(
                "a start solution has length $(length(x)), but $n variable(s) are " *
                    "tracked.",
            ),
        )
    end
    return nothing
end

"""
    solve(G, F, starts, alg = Continuation(), exec = Threaded())

Track the solutions `starts` of `G` to `F` along `γ·t·G(x) + (1 - t)·F(x)`,
with `γ` drawn from the algorithm's seed.

Both systems must be parameter-free and of the same size; fix a parametric one
with [`fix_parameters`](@ref). A homogeneous pair is tracked on a random affine
chart, so `starts` may be any projective representatives.

`starts` may be a vector of solution vectors, a [`Result`](@ref), or a
[`ResultIterator`](@ref).

# Example
```julia
@polyvar x y a b
F = System([x^2 - a, x * y - a + b]; variables = [x, y], parameters = [a, b])
solve(fix_parameters(F, [1, 0]), fix_parameters(F, [2, 4]), [[1, 1]])
```
"""
function solve(
        G::CloneableSystem, F::CloneableSystem, starts::StartsLike,
        alg::Continuation = Continuation(), exec::E = Threaded(),
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(CommonSolve.init(G, F, starts, alg, exec))
end

function CommonSolve.init(
        G::CloneableSystem,
        F::CloneableSystem,
        starts::StartsLike,
        alg::Continuation = Continuation(),
        exec::E = Threaded(),
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_start_target(G, F)
    check_no_subspace_coords(alg.coords, "`solve(G, F, starts)`")

    seed = algorithm_seed(alg)
    rng = Random.MersenneTwister(seed)
    γ = random_gamma(rng)
    chart = is_homogeneous(F) ? random_affine_chart(rng, F) : ComplexF64[]

    points = start_points(starts)
    check_start_length(points, nvariables(F))
    isempty(chart) || place_on_chart!(points, chart)

    builder = StartTargetBuilder(
        G, F, chart, γ, algorithm_tracker_options(alg), algorithm_endgame_options(alg),
    )
    return solve_cache(
        exec, builder, points, seed, ExcessCheckers(), algorithm_show_progress(alg),
        early_stop_callback(alg),
    )
end

# ── solve(H, starts) ───────────────────────────────────────────────────────

# A chart row makes the start points projective representatives.
place_on_chart!(::Vector{Vector{ComplexF64}}, ::AbstractHomotopy)::Nothing = nothing

place_on_chart!(
    points::Vector{Vector{ComplexF64}}, H::AffineChartHomotopy,
)::Nothing = place_on_chart!(points, H.chart)

function place_on_chart!(
        points::Vector{Vector{ComplexF64}}, chart::Vector{ComplexF64},
    )::Nothing
    for x in points
        on_chart!(x, chart)
    end
    return nothing
end

function homotopy_cache(
        exec::E, builder::AbstractPathBuilder, H::AbstractHomotopy, starts,
        alg::Continuation,
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_no_subspace_coords(alg.coords, "`solve(H, starts)`")
    m, n = size(H)
    m >= n || throw(
        ArgumentError(
            "the homotopy has $m equation(s) in $n variables. The solution set is " *
                "positive-dimensional; only square or overdetermined homotopies with " *
                "finitely many solutions are supported.",
        ),
    )
    points = start_points(starts)
    check_start_length(points, n)
    place_on_chart!(points, H)
    return solve_cache(
        exec, builder, points, algorithm_seed(alg), ExcessCheckers(), algorithm_show_progress(alg),
        early_stop_callback(alg),
    )
end

"""
    solve(H::AbstractHomotopy, starts, alg = Continuation(), exec = Threaded())

Track the solutions `starts` of `H(x, 1)` to `t = 0`.

Start points are in `H`'s own coordinates, except for an
[`AffineChartHomotopy`](@ref), which takes projective representatives.

Anything but `Serial()`, the default `Threaded()` included, rebuilds `H` per
task, since it owns the buffers it evaluates through. Custom homotopies use
`deepcopy` by default. If a type cannot be deep-copied safely or cheaply, pass
`Serial()`, or use `solve(build_homotopy, starts, alg, exec)` to construct one
independent homotopy per worker.

# Example
```julia
@polyvar x y a b
F = System([x^2 - a, x * y - a + b]; variables = [x, y], parameters = [a, b])
solve(ParameterHomotopy(F, [1, 0], [2, 4]), [[1, 1]])
```
"""
function solve(
        H::AbstractHomotopy, starts::StartsLike,
        alg::Continuation = Continuation(), exec::E = Threaded(),
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(CommonSolve.init(H, starts, alg, exec))
end

function CommonSolve.init(
        H::AbstractHomotopy,
        starts::StartsLike,
        alg::Continuation = Continuation(),
        exec::E = Threaded(),
    )::SolveCache{E} where {E <: AbstractExecutor}
    builder = homotopy_builder(
        exec, H, algorithm_tracker_options(alg), algorithm_endgame_options(alg),
    )
    return homotopy_cache(exec, builder, H, starts, alg)
end

homotopy_builder(
    ::Serial, H::AbstractHomotopy, tracker_options::TrackerOptions,
    endgame_options::EndgameOptions,
) = SharedHomotopyBuilder(H, tracker_options, endgame_options)

function homotopy_builder(
        ::AbstractExecutor, H::AbstractHomotopy, tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    )
    clone_homotopy(H)   # a homotopy that cannot be rebuilt fails here, not in a task
    return ClonedHomotopyBuilder(H, tracker_options, endgame_options)
end

"""
    solve(build_homotopy::Function, starts, alg, exec)

Track the solutions `starts` of `H(x, 1)` to `t = 0`, where
`H = build_homotopy()`, one homotopy per task.

Every call must allocate a homotopy sharing nothing mutable with the others. One
built around an existing system's evaluator does *not* qualify: the evaluator
carries the interpreter tapes.
"""
function solve(
        build_homotopy::Function, starts::StartsLike,
        alg::Continuation, exec::E,
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(CommonSolve.init(build_homotopy, starts, alg, exec))
end

function CommonSolve.init(
        build_homotopy::Function,
        starts::StartsLike,
        alg::Continuation,
        exec::E,
    )::SolveCache{E} where {E <: AbstractExecutor}
    H = build_homotopy()
    H isa AbstractHomotopy || throw(
        ArgumentError(
            "the first argument returned a $(typeof(H)); `solve(build_homotopy, " *
                "starts, exec)` needs a function returning an `AbstractHomotopy`.",
        ),
    )
    builder = HomotopyBuilder(
        build_homotopy, algorithm_tracker_options(alg), algorithm_endgame_options(alg),
    )
    return homotopy_cache(exec, builder, H, starts, alg)
end

# Passing only an executor selects the default algorithm.
for f in (:(solve), :(CommonSolve.init))
    @eval begin
        $f(
            G::CloneableSystem, F::CloneableSystem, starts::StartsLike, exec::E,
        ) where {E <: AbstractExecutor} = $f(G, F, starts, Continuation(), exec)
        $f(H::AbstractHomotopy, starts::StartsLike, exec::E) where {E <: AbstractExecutor} =
            $f(H, starts, Continuation(), exec)
        $f(build_homotopy::Function, starts::StartsLike, exec::E) where {E <: AbstractExecutor} =
            $f(build_homotopy, starts, Continuation(), exec)

        $f(
            H::Homotopy, starts::StartsLike, alg::Continuation = Continuation(),
            exec::E = Threaded(),
        ) where {E <: AbstractExecutor} = $f(as_homotopy(H), starts, alg, exec)
        $f(H::Homotopy, starts::StartsLike, exec::E) where {E <: AbstractExecutor} =
            $f(as_homotopy(H), starts, Continuation(), exec)

        $f(
            ::CloneableSystem, ::CloneableSystem, starts,
            ::Continuation = Continuation(), ::AbstractExecutor = Threaded(),
        ) = bad_starts(starts)
        $f(
            ::CloneableSystem, ::CloneableSystem, starts, ::AbstractExecutor,
        ) = bad_starts(starts)

        $f(
            ::AbstractHomotopy, starts, ::Continuation = Continuation(),
            ::AbstractExecutor = Threaded(),
        ) = bad_starts(starts)
        $f(::AbstractHomotopy, starts, ::AbstractExecutor) = bad_starts(starts)

        $f(
            ::Homotopy, starts, ::Continuation = Continuation(),
            ::AbstractExecutor = Threaded(),
        ) = bad_starts(starts)
        $f(::Homotopy, starts, ::AbstractExecutor) = bad_starts(starts)

        $f(::Function, starts, ::Continuation, ::AbstractExecutor) =
            bad_starts(starts)
        $f(::Function, starts, ::AbstractExecutor) = bad_starts(starts)
    end
end
