function check_square_or_overdetermined(F::CloneableSystem)::Nothing
    return with_system_shape(F) do shape
        check_square_or_overdetermined(shape, F)
    end
end

check_square_or_overdetermined(::SquareShape, ::CloneableSystem)::Nothing = nothing
check_square_or_overdetermined(::OverdeterminedShape, ::CloneableSystem)::Nothing = nothing
function check_square_or_overdetermined(
        ::UnderdeterminedShape, F::CloneableSystem,
    )::Nothing
    m, n = size(F)
    throw(
        ArgumentError(
            "The system has $m equation(s) in $n variables. The solution set is " *
                "positive-dimensional; only square or overdetermined systems with " *
                "finitely many solutions are supported.",
        ),
    )
end

function check_projective_determined(F::CloneableSystem, route::String)::Nothing
    m, n = size(F)
    m + 1 >= n || throw(
        ArgumentError(
            "$route puts the homogeneous system on an affine chart, so $m equation(s) " *
                "in $n variables give $(m + 1). The projective solution set is " *
                "positive-dimensional; only finitely many solutions are supported.",
        ),
    )
    return nothing
end

is_grouped(F::System)::Bool = !isempty(F.variable_groups)
is_grouped(::CloneableSystem)::Bool = false

check_single_group(::CloneableSystem)::Nothing = nothing

function check_single_group(F::System)::Nothing
    M = length(variable_groups(F))
    M <= 1 || throw(
        ArgumentError(
            "The system has $M variable groups, which need one affine chart per " *
                "group. Only `solve(F, TotalDegree())` charts per group; this " *
                "route charts the variables as a whole.",
        ),
    )
    return nothing
end

function init_projective(
        F::CloneableSystem, alg::TotalDegree, run::RunSettings{E}, route::String,
    )::SolveCache{E} where {E <: AbstractExecutor}
    # Before the count check, whose message is confusing for grouped input.
    check_single_group(F)
    check_projective_determined(F, route)
    L = full_subspace(nvariables(F))
    return CommonSolve.init(SlicedSystem(F, L, seeded_chart(F, L, run.seed)), alg, run)
end

function check_parameter_free(F::CloneableSystem, route::String)::Nothing
    np = nparameters(F)
    np == 0 || throw(
        ArgumentError(
            "$route requires a parameter-free system, but the system has $np " *
                "parameter(s). Fix them first with `fix_parameters(F, p)`, or track " *
                "from known start solutions with a parameter homotopy " *
                "(`solve(F, starts, p_start, p_target)`).",
        ),
    )
    return nothing
end

# `System` records a non-polynomial equation with degree `-1`.
function check_polynomial(F::System, route::String)::Nothing
    any(<(0), F.degrees) || return nothing
    throw(
        ArgumentError(
            "$route requires a system that is polynomial in its variables, but at " *
                "least one equation uses division by a variable, a negative power, " *
                "or a unary function of a variable. Clear denominators first, or " *
                "track from known start solutions with a parameter homotopy or " *
                "`Monodromy`.",
        ),
    )
end

check_polynomial(F::FixedParameterSystem, route::String)::Nothing =
    check_polynomial(F.system, route)

function check_polynomial(C::CompositionSystem, route::String)::Nothing
    any(<(0), degrees(C)) || return nothing
    throw(
        ArgumentError(
            "$route requires a composition whose stages are polynomial in their " *
                "variables, but at least one stage equation uses division by a " *
                "variable, a negative power, or a unary function of a variable. " *
                "Clear denominators first, or track from known start solutions " *
                "with a parameter homotopy or `Monodromy`.",
        ),
    )
end

function CommonSolve.init(
        F::CloneableSystem, alg::TotalDegree,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_parameter_free(F, "`TotalDegree`")
    check_polynomial(F, "`TotalDegree`")
    # A grouped system is homogeneous per group, so grouping is decided first.
    is_grouped(F) && return init_multi_homogeneous(F, alg, run)
    is_homogeneous(F) && return init_projective(F, alg, run, "`TotalDegree`")
    check_square_or_overdetermined(F)

    rng = Random.MersenneTwister(run.seed)
    γ = random_gamma(rng)
    return init_total_degree_shaped(F, alg, run, rng, γ)
end

function init_total_degree_shaped(
        F::CloneableSystem, alg::TotalDegree, run::RunSettings{E},
        rng::Random.MersenneTwister, γ::ComplexF64,
    )::SolveCache{E} where {E <: AbstractExecutor}
    return with_system_shape(F) do shape
        init_total_degree(shape, F, alg, run, rng, γ)
    end
end

function init_total_degree(
        shape::UnderdeterminedShape, F::CloneableSystem, ::TotalDegree, ::RunSettings{E},
        ::Random.MersenneTwister, ::ComplexF64,
    )::SolveCache{E} where {E <: AbstractExecutor}
    return check_square_or_overdetermined(shape, F)
end

function init_total_degree(
        ::SquareShape, F::CloneableSystem, alg::TotalDegree, run::RunSettings{E},
        ::Random.MersenneTwister, γ::ComplexF64,
    )::SolveCache{E} where {E <: AbstractExecutor}
    degs = degrees(F)
    route = TotalDegreeRoute(total_degree_startevaluator(degs), F, γ)
    plan = TrackingPlan(route, total_degree_start_solutions(degs), alg, run)
    return SolveCache(run, plan, alg)
end

function init_total_degree(
        ::OverdeterminedShape, F::CloneableSystem, alg::TotalDegree,
        run::RunSettings{E}, rng::Random.MersenneTwister, γ::ComplexF64,
    )::SolveCache{E} where {E <: AbstractExecutor}
    n = nvariables(F)
    A, perm, excess_checker =
        square_up(rng, clone_system_evaluator(F), degrees(F), alg.excess_residual_tol)
    degs = degrees(F)[perm[1:n]]
    route = TotalDegreeRoute(total_degree_startevaluator(degs), F, γ; A, perm)
    plan = TrackingPlan(
        route, total_degree_start_solutions(degs), alg, run, ExcessCheckers([excess_checker]),
    )
    return SolveCache(run, plan, alg)
end

# `start_solution` is copied: the caller's `starts` vector outlives the result.
function track_path!(
        eg::EndgameTracker, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    track!(eg, x₀)
    return PathResult(eg; path_number = k, start_solution = copy(x₀))
end

"""
    solve(F::System, alg = TotalDegree(); run...)

Solve a polynomial system using homotopy continuation.

The algorithm decides what is computed and so the type of the result:
`solve(F, TotalDegree())`, `solve(slice(F, L), TotalDegree())` and every other
path-tracking route return a [`Result`](@ref), `solve(F, Witness())` and
`solve(F, L, Witness(TotalDegree()))` a [`WitnessSet`](@ref),
`solve(F, Regeneration())` a vector of witness sets, `solve(F, Decomposition())` a
[`NumericalIrreducibleDecomposition`](@ref), `solve(F, Monodromy())` a
[`MonodromyResult`](@ref), and a [`Sweep`](@ref) one entry per target.

Every route takes a [`System`](@ref), a [`CompositionSystem`](@ref), a
[`FixedParameterSystem`](@ref) or a [`SlicedSystem`](@ref) for `F`; build a `System` from polynomials or
[`Expression`](@ref)s first. A route that cannot use one of them throws an `ArgumentError` for it.

`F` must be parameter-free; for a parametric system fix the values first with
[`fix_parameters`](@ref).

A homogeneous `F` is solved projectively, on a random affine chart drawn from the
run's `seed`. One equation fewer than there are variables is therefore square,
and the returned solutions are representatives of projective points, so any two of
them that agree up to a complex scaling are the same solution.

A [`CompositionSystem`](@ref) is accepted too: the total-degree start system
needs only the composed degrees, which are folded from the stages, so the
equations are never rebuilt.
"""
function solve(
        F::CloneableSystem,
        alg::TotalDegree,
        run::RunSettings{E},
    )::Result where {E <: AbstractExecutor}
    cache::SolveCache = CommonSolve.init(F, alg, run)
    return CommonSolve.solve!(cache)
end

function solve(F::CloneableSystem, run::RunSettings{E})::Result where {E <: AbstractExecutor}
    return solve(F, TotalDegree(), run)
end

function CommonSolve.init(
        F::CloneableSystem, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    return CommonSolve.init(F, TotalDegree(), run)
end

"""
    npaths(F::System, alg = TotalDegree(); seed) -> Int

Number of paths [`solve`](@ref) would track for `F` under `alg`, without tracking
any of them. Throws whatever `solve` would throw for input it cannot handle.
`seed` is the run keyword of `solve`: it draws the combination that squares up an
overdetermined `F` and the chart of a homogeneous one.

For a system built with `variable_groups` this is the multi-homogeneous Bezout
number, which is at most the total Bezout number and usually far below it.

# Example
```julia
@polyvar x y
npaths(System([x * y - 2, x^2 - 4]))                                # 4
npaths(System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]]))  # 2
```
"""
function npaths(
        F::CloneableSystem, alg::TotalDegree = TotalDegree();
        seed::Integer = rand(Random.RandomDevice(), UInt32),
    )::Int
    run = RunSettings(; executor = SerialExecutor(), seed, show_progress = false)
    return length(CommonSolve.init(F, alg, run).plan.starts)
end

# The mixed volume rather than a solve, whose start solutions would be discarded.
function npaths(
        F::CloneableSystem, alg::Polyhedral;
        seed::Integer = rand(Random.RandomDevice(), UInt32),
    )::Int
    s = RunSettings(; seed).seed
    return with_polyhedral_system(as_system(F), alg, s) do G
        support_mixed_volume(polyhedral_support(G, alg, s))
    end
end

"""
    mixed_volume(F::System) -> Int

Mixed volume (BKK bound) of the Newton polytopes of `F`: the number of solutions
with all coordinates non-zero, counted with multiplicity, for a generic system
with `F`'s support. This is the number of paths
`solve(F, Polyhedral(; only_torus = true))` tracks.

An overdetermined `F` is squared up and a homogeneous one is put on an affine
chart first, as [`Polyhedral`](@ref) does.
"""
mixed_volume(F::System)::Int = npaths(F, Polyhedral(; only_torus = true))

"""
    SemialgebraicSetsHCSolver(alg = TotalDegree(); real_tol, compile, run...)

A `SemialgebraicSets.AbstractAlgebraicSolver` backed by homotopy continuation,
for use with `SemialgebraicSets.@set` and `algebraicset`. Load SemialgebraicSets
to make it available.

`alg` (a [`TotalDegree`](@ref) or [`Polyhedral`](@ref)) and the run keywords
`executor`, `seed` and `show_progress` are forwarded to [`solve`](@ref), with the
same defaults; the seed is drawn once, so every solve of one solver repeats it.
`compile` goes to [`System`](@ref), and `real_tol` to [`real_solutions`](@ref),
which is what selects the returned points.

With SemialgebraicSets loaded, [`solve`](@ref) also takes an algebraic set
directly and returns the full [`Result`](@ref).

```julia
using HomotopyContinuation, SemialgebraicSets
@polyvar x y
collect(SemialgebraicSets.@set x^2 == 1 && y^2 == 2 SemialgebraicSetsHCSolver())
```
"""
function SemialgebraicSetsHCSolver(args...; kwargs...)
    Base.@nospecialize args kwargs
    # The extension's zero-argument method is more specific than this `Vararg` one,
    # so it takes over once SemialgebraicSets is loaded.
    throw(
        ArgumentError(
            "`SemialgebraicSetsHCSolver` needs the SemialgebraicSets extension. " *
                "Run `using SemialgebraicSets`.",
        ),
    )
end

function solve(
        F::CloneableSystem, alg::Polyhedral, run::RunSettings{E},
    )::Result where {E <: AbstractExecutor}
    cache::SolveCache = CommonSolve.init(F, alg, run)
    return CommonSolve.solve!(cache)
end

function CommonSolve.init(
        F::Union{CompositionSystem, FixedParameterSystem, SlicedSystem}, alg::Polyhedral,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    return CommonSolve.init(as_system(F), alg, run)
end

"""
    solve(F::System, starts, p_start, p_target, alg = Continuation(); run...)

Track the solutions `starts` of `F(x; p_start)` to `F(x; p_target)` along a
parameter homotopy, moving the parameters linearly and leaving the equations
untouched.

`starts` may be a vector of solution vectors, a [`Result`](@ref), or a
[`ResultIterator`](@ref), as on every route that takes start solutions.

# Example
```julia
@polyvar x y a
F = System([x^2 - a, y^2 - a]; variables = [x, y], parameters = [a])
r₁ = solve(fix_parameters(F, [1.0]))
solve(F, r₁, [1.0], [4.0])
```
"""
function solve(
        F::CloneableSystem,
        starts::StartsLike,
        p_start::AbstractVector{<:Number},
        p_target::AbstractVector{<:Number},
        alg::Continuation,
        run::RunSettings{E},
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(
        CommonSolve.init(F, starts, p_start, p_target, alg, run),
    )
end

function CommonSolve.init(
        F::CloneableSystem,
        starts::StartsLike,
        p_start::AbstractVector{<:Number},
        p_target::AbstractVector{<:Number},
        alg::Continuation,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_square_or_overdetermined(F)
    check_no_subspace_coords(alg.coords, "A parameter homotopy")
    F isa FixedParameterSystem && throw(
        ArgumentError(
            "a parameter homotopy moves the parameters, which a " *
                "`FixedParameterSystem` has fixed; pass the parametric system.",
        ),
    )
    np = nparameters(F)
    np > 0 || throw(
        ArgumentError(
            "a parameter homotopy requires a parametric system, but the system has " *
                "no parameters.",
        ),
    )
    length(p_start) == np || throw(
        ArgumentError(
            "p_start has length $(length(p_start)), but the system has $np parameter(s).",
        ),
    )
    length(p_target) == np || throw(
        ArgumentError(
            "p_target has length $(length(p_target)), but the system has $np parameter(s).",
        ),
    )

    route = ParameterRoute(F, ComplexF64.(p_start), ComplexF64.(p_target))
    return SolveCache(run, TrackingPlan(route, start_points(starts), alg, run), alg)
end

for f in (:(solve), :(CommonSolve.init))
    @eval begin
        $f(
            F::CloneableSystem, starts::StartsLike, p_start::AbstractVector{<:Number},
            p_target::AbstractVector{<:Number}, run::RunSettings{E},
        ) where {E <: AbstractExecutor} =
            $f(F, starts, p_start, p_target, Continuation(), run)

        $f(
            ::CloneableSystem, starts, ::AbstractVector{<:Number},
            ::AbstractVector{<:Number}, ::Continuation,
            ::RunSettings,
        ) = bad_starts(starts)

        $f(
            ::CloneableSystem, starts, ::AbstractVector{<:Number},
            ::AbstractVector{<:Number}, ::RunSettings,
        ) = bad_starts(starts)
    end
end
