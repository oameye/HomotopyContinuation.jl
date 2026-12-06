"""
    Polyhedral(; only_torus, early_stop_callback, excess_residual_tol, options...)

Algorithm that constructs a polyhedral (BKK-optimal) start system using mixed subdivisions.
The number of paths tracked equals the mixed volume, which is at most the Bezout bound.

## Options

* `only_torus = false`: compute only the solutions with all coordinates non-zero.
  That start system tracks [`mixed_volume`](@ref) paths, fewer than the default,
  which pads every support with the zero exponent vector so that the solutions on
  the coordinate hyperplanes are found as well.
* `early_stop_callback`: called with each successful [`PathResult`](@ref); returning
  `true` stops the run. Stops nothing by default.
* `excess_residual_tol = 0.0`: see [`excess_residual_tol`](@ref). Non-negative.
* `options...`: the keywords `tracker_options`, `endgame_options`, `seed` and `show_progress`.

# Examples
```julia
@polyvar x y
result = solve(System([x^2 + y - 1, x*y - 2]), Polyhedral())

# Only the solutions in the torus
result = solve(F, Polyhedral(; only_torus = true))

# Tune tracker options
result = solve(F, Polyhedral(; tracker_options = TrackerOptions(; max_steps = 500)))
```
"""
struct Polyhedral <: AbstractAlgorithm
    common::CommonOptions
    early_stop::EarlyStop
    only_torus::Bool
    excess_residual_tol::Float64
end

Polyhedral(;
    only_torus::Bool = false,
    early_stop_callback = never_stop,
    excess_residual_tol::Real = 0.0,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
    seed::UInt32 = rand(Random.RandomDevice(), UInt32),
    show_progress::Bool = true,
) = Polyhedral(
    CommonOptions(tracker_options, endgame_options, seed, show_progress),
    to_early_stop(early_stop_callback),
    only_torus,
    checked_excess_residual_tol(excess_residual_tol),
)

early_stop_callback(alg::Polyhedral)::EarlyStop = alg.early_stop

excess_residual_tol(alg::Polyhedral)::Float64 = alg.excess_residual_tol

# Every option but `common` survives, so a new field reaches `reseed`/`without_progress` here.
with_common(alg::Polyhedral, common::CommonOptions)::Polyhedral = Polyhedral(
    common, alg.early_stop, alg.only_torus, alg.excess_residual_tol,
)

# A parent derives its children's seeds from its own, so one top-level seed
# reproduces every stage.
reseed(alg::Polyhedral, seed::UInt32)::Polyhedral =
    with_common(alg, with_seed(alg.common, seed))

without_progress(alg::Polyhedral)::Polyhedral = with_common(alg, without_progress(alg.common))

struct SupportSystem
    kernels::EvaluatorKernels
end

SupportSystem(spec::SystemSpec)::SupportSystem =
    SupportSystem(lower(spec, CompileMode.INTERPRETED))

struct PolyhedralRoute <: PathRoute
    support_system::SupportSystem
    support::Vector{Matrix{Int32}}
    lifting::Vector{Vector{Int32}}
    start_coeffs::Vector{Vector{ComplexF64}}
    target_coeffs::Vector{Vector{ComplexF64}}
end

worker_pool(::PolyhedralRoute)::WorkerPool{PolyhedralWorkerState} =
    WorkerPool{PolyhedralWorkerState}()

toric_options(o::TrackerOptions)::TrackerOptions = TrackerOptions(;
    max_steps = o.max_steps,
    max_step_size = o.max_step_size,
    max_initial_step_size = min(o.max_initial_step_size, 0.2),
    extended_precision = o.extended_precision,
    min_step_size = o.min_step_size,
    a = o.a,
    β_a = o.β_a,
    β_ω = o.β_ω,
    β_τ = o.β_τ,
    strict_β_τ = o.strict_β_τ,
)

# The coefficient vectors are shared read-only across workers: the `ToricHomotopy`
# and `CoefficientHomotopy` constructors copy into independent buffers. The toric
# homotopy is coupled to its tracker: `update_weights!` mutates the exact one the
# tracker's `HomotopyEvaluator` captured.
function path_worker(plan::TrackingPlan{PolyhedralRoute})::PolyhedralWorkerState
    r = plan.route
    toric_eval = clone_system_evaluator(r.support_system)
    toric_H = ToricHomotopy(toric_eval, r.start_coeffs)
    toric_tracker = Tracker(
        HomotopyEvaluator(toric_H); options = toric_options(plan.tracker_options),
    )
    coeff_H = CoefficientHomotopy(
        clone_system_evaluator(r.support_system),
        reduce(vcat, r.start_coeffs), reduce(vcat, r.target_coeffs),
    )
    coeff_tracker = endgame_tracker(coeff_H, plan.tracker_options, plan.endgame_options)
    n = size(toric_eval)[2]
    return PolyhedralWorkerState(
        toric_H, toric_tracker, coeff_tracker, Vector{ComplexF64}(undef, n),
    )
end

const PolyhedralStart = Tuple{MixedSubdivisions.MixedCell, Vector{ComplexF64}}

function (plan::TrackingPlan{PolyhedralRoute, PolyhedralStart})(
        ws::PolyhedralWorkerState, i::Int,
    )::PathResult
    cell, x₀ = plan.starts[i]
    r = plan.route
    return track_polyhedral_path!(ws, r.support, r.lifting, cell, x₀, i)
end

start_points(starts::Vector{PolyhedralStart})::Vector{Vector{ComplexF64}} =
    [copy(x) for (_, x) in starts]

# Exponent columns are sorted so the squared-up support is deterministic.
function randomize_support(
        support::Vector{Matrix{Int32}},
        coeffs::Vector{Vector{ComplexF64}},
        A::FSMat{ComplexF64},
        perm::Vector{Int},
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}}
    n, k = size(A)
    new_support = Vector{Matrix{Int32}}(undef, n)
    new_coeffs = Vector{Vector{ComplexF64}}(undef, n)
    for i in 1:n
        acc = Dict{Vector{Int32}, ComplexF64}()
        S_i = support[perm[i]]
        c_i = coeffs[perm[i]]
        for t in axes(S_i, 2)
            col = S_i[:, t]
            acc[col] = get(acc, col, zero(ComplexF64)) + c_i[t]
        end
        for j in 1:k
            S_j = support[perm[n + j]]
            c_j = coeffs[perm[n + j]]
            a = A[i, j]
            for t in axes(S_j, 2)
                col = S_j[:, t]
                acc[col] = get(acc, col, zero(ComplexF64)) + a * c_j[t]
            end
        end
        exponents = stable_sort!(collect(keys(acc)), isless)
        new_support[i] = reduce(hcat, exponents)
        new_coeffs[i] = ComplexF64[acc[e] for e in exponents]
    end
    return new_support, new_coeffs
end

# `derivative_variable == 0` takes no derivative. The key format is shared with the
# polynomial frontend's `MonomialCache`, so identical monomials collapse to one tape slot.
function support_monomial_key(
        compiler::TapeCompiler, support::Matrix{Int32},
        term::Int, derivative_variable::Int,
    )::MonomialKey
    data = Int32[]
    for variable in axes(support, 1)
        exponent = support[variable, term]
        variable == derivative_variable && (exponent -= one(Int32))
        iszero(exponent) && continue
        push!(data, compiler.var_slots[variable])
        push!(data, exponent)
    end
    return MonomialKey(data)
end

function support_term_parts!(
        cache::MonomialCache, parameter::Int, key::MonomialKey, multiplier::Int = 1,
    )::Tuple{Int32, Int32}
    monomial_slot = cached_monomial_slot!(cache, key)
    monomial_slot = coeff_mul_slot!(cache.compiler, ComplexF64(multiplier), monomial_slot)
    return cache.compiler.param_slots[parameter], monomial_slot
end

function compile_support_equation!(
        cache::MonomialCache, support::Matrix{Int32}, parameter_offset::Int,
    )::Int32
    terms = Vector{Tuple{Int32, Int32}}(undef, size(support, 2))
    for term in axes(support, 2)
        key = support_monomial_key(cache.compiler, support, term, 0)
        terms[term] = support_term_parts!(cache, parameter_offset + term, key)
    end
    return compile_sum_products!(cache.compiler, terms)
end

function compile_support_derivative!(
        cache::MonomialCache, support::Matrix{Int32},
        parameter_offset::Int, variable::Int,
    )::Int32
    terms = Tuple{Int32, Int32}[]
    for term in axes(support, 2)
        exponent = support[variable, term]
        iszero(exponent) && continue
        key = support_monomial_key(cache.compiler, support, term, variable)
        push!(
            terms,
            support_term_parts!(cache, parameter_offset + term, key, Int(exponent)),
        )
    end
    isempty(terms) && return get_constant_slot!(cache.compiler, zero(ComplexF64))
    return compile_sum_products!(cache.compiler, terms)
end

function support_parameter_count(support::Vector{Matrix{Int32}})::Int
    count = 0
    for A in support
        count += size(A, 2)
    end
    return count
end

function build_support_instruction_sequence(
        support::Vector{Matrix{Int32}}, include_jacobian::Bool,
    )::InstructionSequence
    nequations = length(support)
    nvariables = size(first(support), 1)
    nparams = support_parameter_count(support)
    compiler = TapeCompiler(nvariables, nparams)
    initialize_placeholder_slots!(compiler, nvariables, nparams)
    cache = MonomialCache(compiler)

    parameter_offsets = Vector{Int}(undef, nequations)
    offset = 0
    for equation in eachindex(support)
        parameter_offsets[equation] = offset
        offset += size(support[equation], 2)
    end

    result_slots = Int32[]
    sizehint!(result_slots, nequations * (include_jacobian ? nvariables + 1 : 1))
    for equation in eachindex(support)
        push!(
            result_slots,
            compile_support_equation!(
                cache, support[equation], parameter_offsets[equation],
            ),
        )
    end
    if include_jacobian
        for variable in 1:nvariables
            for equation in eachindex(support)
                push!(
                    result_slots,
                    compile_support_derivative!(
                        cache, support[equation], parameter_offsets[equation], variable,
                    ),
                )
            end
        end
    end

    return finalize_compiler(
        Val(false), compiler, result_slots,
        nvariables, nparams, nequations,
    )
end

function build_support_system(support::Vector{Matrix{Int32}})::SupportSystem
    return SupportSystem(
        SystemSpec(
            build_support_instruction_sequence(support, false),
            build_support_instruction_sequence(support, true),
            (length(support), size(first(support), 1)),
            support_parameter_count(support),
        ),
    )
end

clone_system_evaluator(system::SupportSystem)::SystemEvaluator = system.kernels()

const PolyhedralSourceData =
    Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}, ExcessCheckers}

function polyhedral_source_data(
        ::SquareShape, ::Random.MersenneTwister, F::System, ::Float64,
    )::PolyhedralSourceData
    source_support, source_coeffs = support_coefficients(F)
    return source_support, source_coeffs, ExcessCheckers()
end

# `with_polyhedral_system` rejects an underdetermined system before the support is
# read, so this arm raises that same error rather than leaving the branch a hole.
polyhedral_source_data(
    shape::UnderdeterminedShape, ::Random.MersenneTwister, F::System, ::Float64,
)::PolyhedralSourceData = check_square_or_overdetermined(shape, F)

function polyhedral_source_data(
        ::OverdeterminedShape, rng::Random.MersenneTwister, F::System,
        excess_residual_tol::Float64,
    )::PolyhedralSourceData
    source_support, source_coeffs = support_coefficients(F)
    A, perm, checker = square_up(rng, F, excess_residual_tol)
    randomized_support, randomized_coeffs =
        randomize_support(source_support, source_coeffs, A, perm)
    return randomized_support, randomized_coeffs, ExcessCheckers([checker])
end

# `System` caches parameter-free supports as dense, nonnegative `Int32`
# matrices. MixedSubdivisions' public matrix entry point deliberately accepts
# arbitrary integer matrices, so it normalizes every support before building
# the regeneration traverser. That normalization is redundant here and pulls
# a broad reduction/broadcast graph into the cold polyhedral path.
# Keep this constructor synchronized with `MixedSubdivisions.MixedCellIterator`
# (MixedSubdivisions 1.3). The public `traverser(support)` always calls
# `normalize_supports`, which costs ~1.5s of cold compilation; replace this iterator
# and its explicit-imports allowlist entries once MixedSubdivisions offers a public
# non-normalizing entry point.
function canonical_mixed_cell_iterator(
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
    )
    n = length(support)
    start_traverser = MixedSubdivisions.RegenerationTraverser(support)

    indices = fill((1, 2), n)
    indexing = MixedSubdivisions.CayleyIndexing(Int[size(A, 2) for A in support])
    cayley = MixedSubdivisions.cayley(support)
    target_cell = MixedSubdivisions.MixedCellTable(
        indices, cayley, indexing; fill_circuit_table = false,
    )

    n_lifts = sum(length, lifting)
    target_lifting = Vector{Int32}(undef, n_lifts)
    offset = 0
    for lift in lifting
        copyto!(target_lifting, offset + 1, lift, 1, length(lift))
        offset += length(lift)
    end
    target_traverser = MixedSubdivisions.MixedCellTableTraverser(
        target_cell,
        cayley,
        -target_lifting,
        MixedSubdivisions.LexicographicOrdering(),
    )

    return MixedSubdivisions.MixedCellIterator(
        start_traverser,
        target_traverser,
        # Fresh traversers, so no earlier iteration has to be rebuilt from keywords.
        false,
        (;),
        support,
        lifting,
        MixedSubdivisions.MixedCell(n),
        zeros(n, n),
        zeros(n),
    )
end

function fine_mixed_cells_canonical(
        support::Vector{Matrix{Int32}},
        lifting_sampler,
        max_tries::Int,
    )::Tuple{Vector{MixedSubdivisions.MixedCell}, Vector{Vector{Int32}}}
    lifting = Vector{Int32}[Int32[] for _ in support]
    for attempt in 1:max_tries
        for i in eachindex(support)
            lifting[i] = lifting_sampler(size(support[i], 2), attempt)::Vector{Int32}
        end

        cells = MixedSubdivisions.MixedCell[]
        all_valid = true
        try
            # The traversers are fresh, so iteration starts on the start traverser.
            # `iterate(iter)` would first consider rebuilding them from its keywords.
            iter = canonical_mixed_cell_iterator(support, lifting)
            next = iterate(iter, true)
            while next !== nothing
                cell, state = next
                if !MixedSubdivisions.is_fine(cell)
                    all_valid = false
                    break
                end
                push!(cells, cell)
                next = iterate(iter, state)
            end
        catch err
            err isa InexactError || err isa LinearAlgebra.SingularException ||
                rethrow()
            all_valid = false
        end
        all_valid && return cells, lifting
    end
    has_zero_mixed_volume(support) && return MixedSubdivisions.MixedCell[], lifting
    return fine_mixed_cells_failure()
end

# The mixed cells of `support` sum to this, so it is also the number of paths the
# polyhedral start system tracks. A one-column support is a point: mixed volume 0 by
# multilinearity, but MixedSubdivisions cannot process it.
function support_mixed_volume(support::Vector{Matrix{Int32}})::Int
    any(A -> size(A, 2) < 2, support) && return 0
    return Int(MixedSubdivisions.mixed_volume(support))
end

# A numeric failure is not zero volume.
function has_zero_mixed_volume(support::Vector{Matrix{Int32}})::Bool
    try
        return iszero(support_mixed_volume(support))
    catch err
        if err isa InexactError || err isa LinearAlgebra.SingularException
            return false
        end
        rethrow()
    end
end

@noinline fine_mixed_cells_failure() =
    error("MixedSubdivisions could not compute fine mixed cells")

# Every route's preparation is applied here, so `npaths` reads the support of the
# system a solve tracks. `f` receives the system rather than a return value because
# a chart rewrite builds a differently parameterized `System`.
function with_polyhedral_system(f::F, S::System, alg::Polyhedral) where {F}
    check_parameter_free(S, "`Polyhedral`")
    check_polynomial(S, "`Polyhedral`")
    if is_homogeneous(S)
        check_single_group(S)
        check_projective_determined(S, "`Polyhedral`")
        G = S
        return with_polyhedral_system(
            f, sliced_solve_system(G, full_subspace(nvariables(G)), algorithm_seed(alg)), alg,
        )
    end
    check_square_or_overdetermined(S)
    return f(S)
end

function polyhedral_support(F::System, alg::Polyhedral)::Vector{Matrix{Int32}}
    rng = Random.MersenneTwister(algorithm_seed(alg))
    source_support, _, _ = with_system_shape(F) do shape
        polyhedral_source_data(shape, rng, F, alg.excess_residual_tol)
    end
    return Matrix{Int32}[padded_support(A, alg.only_torus) for A in source_support]
end

# `only_torus` divides each equation by its lowest monomial; otherwise the zero exponent
# vector is added so the solutions on the coordinate hyperplanes are found too.
padded_support(A::Matrix{Int32}, only_torus::Bool)::Matrix{Int32} =
    only_torus ? A .- minimum(A; dims = 2) :
    has_zero_column(A) ? A : hcat(A, zeros(Int32, size(A, 1)))

function CommonSolve.init(
        F::System, alg::Polyhedral,
        exec::E = Threaded(),
    )::SolveCache{E} where {E <: AbstractExecutor}
    return with_polyhedral_system(F, alg) do G
        init_polyhedral(G, alg, exec)
    end
end

function init_polyhedral(
        F::System, alg::Polyhedral, exec::E,
    )::SolveCache{E} where {E <: AbstractExecutor}
    seed = algorithm_seed(alg)
    n = F.nvars

    rng = Random.MersenneTwister(seed)

    source_support, source_coeffs, excess_checkers = with_system_shape(F) do shape
        polyhedral_source_data(shape, rng, F, alg.excess_residual_tol)
    end

    # Drawn before the padding so the RNG stream is deterministic. `cospi`/`sinpi`
    # give exact values at rational π.
    start_coeffs_orig = Vector{Vector{ComplexF64}}(undef, length(source_coeffs))
    for i in eachindex(source_coeffs)
        c = source_coeffs[i]
        nrm = LinearAlgebra.norm(c, Inf)
        start_coeffs_orig[i] = ComplexF64[
            let r = rand(rng), φ = rand(rng)
                (0.9 + 0.2 * r) * complex(cospi(2φ), sinpi(2φ)) * nrm
            end
                for _ in 1:length(c)
        ]
    end

    support = Vector{Matrix{Int32}}(undef, length(source_support))
    target_coeffs = Vector{Vector{ComplexF64}}(undef, length(source_coeffs))
    start_coeffs = Vector{Vector{ComplexF64}}(undef, length(source_coeffs))
    for (i, A) in enumerate(source_support)
        pad = !alg.only_torus && !has_zero_column(A)
        support[i] = padded_support(A, alg.only_torus)
        target_coeffs[i] = pad ?
            push!(copy(source_coeffs[i]), zero(ComplexF64)) : source_coeffs[i]
        start_coeffs[i] = pad ?
            vcat(start_coeffs_orig[i], randn(rng, ComplexF64)) : start_coeffs_orig[i]
    end

    default_lifting_sampler(nterms::Int, attempt::Int = 1) =
        rand(rng, Int32(-2^(10 + attempt)):Int32(2^(10 + attempt)), nterms)
    mixed_cells, lifting = fine_mixed_cells_canonical(support, default_lifting_sampler, 10)

    # No mixed cell means mixed volume 0, so there is no path to track and the cache
    # is built empty.
    max_d_hat = isempty(mixed_cells) ? 1 : maximum(c.volume for c in mixed_cells)
    BSS = BinomialSystemSolver(n; max_d_hat = max_d_hat)
    X = Matrix{ComplexF64}(undef, n, max_d_hat)

    all_starts = PolyhedralStart[]
    for cell in mixed_cells
        d_hat = solve_binomial!(X, BSS, support, start_coeffs, cell)
        for j in 1:d_hat
            x = ComplexF64[X[i, j] for i in 1:n]
            push!(all_starts, (cell, x))
        end
    end

    # The support is lowered directly to the coefficient-parametric tape, which
    # avoids a synthetic DynamicPolynomials -> System compiler round trip.
    route = PolyhedralRoute(
        build_support_system(support), support, lifting, start_coeffs, target_coeffs,
    )
    return SolveCache(exec, TrackingPlan(route, all_starts, alg, excess_checkers), alg)
end

function init_toric!(
        tracker::Tracker,
        x₀::AbstractVector{<:Number},
        t_start::ComplexF64,
        t_end::ComplexF64,
    )::TrackerCode.T
    # The start solutions are exact, so empirically tuned ω and μ replace `init_newton`.
    return init!(
        tracker, x₀, t_start, t_end, 20.0, 1.0e-12, false, 0.2,
    )
end

# For `max_weight >= 10` the path is split in two stages, since `t^w` is numerically
# poor for large `w` and `t` near 1.
function track_toric_phase!(
        tracker::Tracker,
        H::ToricHomotopy,
        x₀::AbstractVector{ComplexF64},
        min_weight::Float64,
        max_weight::Float64,
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        cell::MixedSubdivisions.MixedCell,
    )::TrackerCode.T

    if max_weight < 10.0
        code = init_toric!(tracker, x₀, complex(0.0), complex(1.0))
        if code != TrackerCode.TRACKING
            return code
        end
        while tracker.state.code == TrackerCode.TRACKING
            step!(tracker)
        end
        return tracker.state.code
    end

    t₀ = clamp(0.1^(10.0 / max_weight), 0.9, 1.0 - 1.0e-6)
    code = init_toric!(tracker, x₀, complex(0.0), complex(t₀))
    if code != TrackerCode.TRACKING
        return code
    end
    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker)
    end
    if tracker.state.code != TrackerCode.TRACKER_SUCCESS
        return tracker.state.code
    end

    saved_ω = tracker.state.ω
    saved_μ = tracker.state.μ

    new_min_w, _ = update_weights!(H, support, lifting, cell, NaN, 10.0)
    t_restart = t₀^(1.0 / new_min_w)

    # Carries ω and μ over from the first stage and keeps the step counters.
    code = init!(
        tracker, tracker.state.x, complex(t_restart), complex(1.0), saved_ω, saved_μ,
        false, Inf, true,
    )

    if code != TrackerCode.TRACKING
        return code
    end
    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker)
    end
    return tracker.state.code
end

function track_polyhedral_path!(
        toric_tracker::Tracker, coeff_tracker::EndgameTracker,
        toric_H::ToricHomotopy, support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}}, x_buffer::Vector{ComplexF64},
        cell::MixedSubdivisions.MixedCell, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    min_w, max_w = update_weights!(toric_H, support, lifting, cell, 1.0, NaN)

    code = track_toric_phase!(
        toric_tracker, toric_H, x₀, min_w, max_w, support, lifting, cell,
    )

    if code != TrackerCode.TRACKER_SUCCESS
        return PathResult(
            toric_tracker; path_number = k, start_solution = Vector{ComplexF64}(x₀),
        )
    end

    toric_accepted = toric_tracker.state.accepted_steps
    toric_rejected = toric_tracker.state.rejected_steps

    copyto!(x_buffer, toric_tracker.state.x)

    init!(coeff_tracker, x_buffer, complex(1.0), complex(0.0), NaN, toric_tracker.state.μ)
    while coeff_tracker.state.code == EndgameCode.TRACKING
        step!(coeff_tracker)
    end

    return add_steps(
        PathResult(
            coeff_tracker; path_number = k, start_solution = Vector{ComplexF64}(x₀),
        ),
        toric_accepted, toric_rejected,
    )
end

track_polyhedral_path!(
    ws::PolyhedralWorkerState, support::Vector{Matrix{Int32}},
    lifting::Vector{Vector{Int32}}, cell::MixedSubdivisions.MixedCell,
    x₀::Vector{ComplexF64}, k::Int,
)::PathResult = track_polyhedral_path!(
    ws.toric_tracker, ws.coeff_tracker, ws.toric_homotopy, support, lifting,
    ws.x_buffer, cell, x₀, k,
)
