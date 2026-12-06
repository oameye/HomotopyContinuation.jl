# End-to-end solve benchmarks reporting elapsed time beside path step counts.
#
# Usage:
#   julia --project=benchmark benchmark/runtime/solve.jl
#   julia --project=benchmark benchmark/runtime/solve.jl --samples 5 --output benchmark/solve_output.json
#   julia --project=benchmark benchmark/runtime/solve.jl --cases total_degree_katsura4_interpreted,polyhedral_cyclic5_interpreted
#   julia --project=benchmark -t 4 benchmark/runtime/solve.jl scaling
#   julia --project=benchmark benchmark/runtime/solve.jl --list

using DynamicPolynomials: @polyvar
using HomotopyContinuation
using HomotopyContinuationCertification:
    Certification, CertificationResult, certify, ncertified
using MultivariatePolynomials: differentiate as mp_differentiate
using Printf: @sprintf
using Random: MersenneTwister
using TOML: TOML

const BENCH_SEED = UInt32(0x1234)

struct SolveMetrics
    accepted_steps::Int
    rejected_steps::Int
    total_steps::Int
    npaths::Int
    nsolutions::Int
    has_steps::Bool
end

struct SolveBenchmarkResult
    name::String
    category::String
    median_s::Float64
    min_s::Float64
    samples_s::Vector{Float64}
    metrics::SolveMetrics
    threads::Int
end

function extract_metrics(res::Result)::SolveMetrics
    prs = path_results(res)
    acc = sum(accepted_steps, prs; init = 0)
    rej = sum(rejected_steps, prs; init = 0)
    return SolveMetrics(acc, rej, acc + rej, npaths(res), nsolutions(res), true)
end

function extract_metrics(results::Vector{<:Tuple{Result, Any}})::SolveMetrics
    acc = 0
    rej = 0
    np = 0
    ns = 0
    for (r, _) in results
        m = extract_metrics(r)
        acc += m.accepted_steps
        rej += m.rejected_steps
        np += m.npaths
        ns += m.nsolutions
    end
    return SolveMetrics(acc, rej, acc + rej, np, ns, true)
end

function extract_metrics(res::MonodromyResult)::SolveMetrics
    prs = path_results(res)
    acc = sum(accepted_steps, prs; init = 0)
    rej = sum(rejected_steps, prs; init = 0)
    return SolveMetrics(acc, rej, acc + rej, length(prs), nsolutions(res), true)
end

function extract_metrics(ws::Vector{<:WitnessSet})::SolveMetrics
    return SolveMetrics(0, 0, 0, length(ws), sum(degree, ws; init = 0), false)
end

function extract_metrics(nid::NumericalIrreducibleDecomposition)::SolveMetrics
    total_deg = sum(ds -> sum(ds; init = 0), values(degrees(nid)); init = 0)
    return SolveMetrics(0, 0, 0, ncomponents(nid), total_deg, false)
end

function extract_metrics(cert::CertificationResult)::SolveMetrics
    return SolveMetrics(0, 0, 0, ncertified(cert), ncertified(cert), false)
end

# ── Shared polynomial benchmark systems ──────────────────────────────────────

function katsura_equations(vars, n::Int)
    eqs = [vars[1] + sum(2 * vars[i] for i in 2:(n + 1)) - 1]
    for l in 0:(n - 1)
        eq = -vars[l + 1]
        for i in (-n):n
            j = l - i
            abs(j) <= n && (eq += vars[abs(i) + 1] * vars[abs(j) + 1])
        end
        push!(eqs, eq)
    end
    return eqs
end

function katsura_system(n::Int; compile::CompileMode.T = CompileMode.INTERPRETED)
    @polyvar x[1:(n + 1)]
    return System(katsura_equations(x, n); variables = x, compile = compile)
end

function parametric_katsura_system(n::Int; compile::CompileMode.T = CompileMode.INTERPRETED)
    @polyvar x[1:(n + 1)] p[1:(n + 1)]
    eqs = katsura_equations(x, n)
    peqs = [eqs[i] + p[i] for i in 1:(n + 1)]
    return System(peqs; variables = x, parameters = p, compile = compile)
end

function cyclic_system(n::Int; compile::CompileMode.T = CompileMode.INTERPRETED)
    @polyvar z[1:n]
    eqs = [
        sum(prod(z[(k - 1) % n + 1] for k in j:(j + m)) for j in 1:n)
            for m in 0:(n - 2)
    ]
    push!(eqs, prod(z) - 1)
    return System(eqs; variables = z, compile = compile)
end

function toric_ed_system()
    A = [3 2 1 0; 0 1 2 3]
    d, n = size(A)
    @polyvar tv[1:d] yv[1:n] uv[1:n]
    phi = [prod(tv[i]^A[i, j] for i in 1:d) for j in 1:n]
    dphi = [mp_differentiate(phi[j], tv[i]) for j in 1:n, i in 1:d]
    return System(
        [phi .+ yv .- uv; transpose(dphi) * yv];
        variables = [tv; yv], parameters = uv,
    )
end

function sphere_and_plane_system()
    @polyvar x y z
    return System(
        [(x^2 + y^2 + z^2 - 1) * (x - 0.5), (x^2 + y^2 + z^2 - 1) * (y - 0.5)];
        variables = [x, y, z],
    )
end

function quartic_surface_system()
    @polyvar x y z
    return System([x^4 + 2y^4 + 3z^4 + x * y - 1]; variables = [x, y, z])
end

# ── Case constructors: each returns a zero-arg callable `() -> result` ───────

function build_case(::Val{:total_degree_katsura4_interpreted})
    F = katsura_system(4; compile = CompileMode.INTERPRETED)
    alg = TotalDegree(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:total_degree_katsura4_compiled})
    F = katsura_system(4; compile = CompileMode.COMPILED_ALL)
    alg = TotalDegree(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:polyhedral_cyclic5_interpreted})
    F = cyclic_system(5; compile = CompileMode.INTERPRETED)
    alg = Polyhedral(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:polyhedral_cyclic5_compiled})
    F = cyclic_system(5; compile = CompileMode.COMPILED_ALL)
    alg = Polyhedral(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:parameter_continuation_katsura4})
    F = parametric_katsura_system(4)
    rng = MersenneTwister(101)
    p0 = randn(rng, ComplexF64, 5)
    p1 = randn(rng, ComplexF64, 5)
    starts = solutions(
        solve(fix_parameters(F, p0), TotalDegree(; seed = BENCH_SEED, show_progress = false), Serial()),
    )
    alg = Continuation(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, starts, p0, p1, alg, Serial())
end

function build_case(::Val{:parameter_sweep_katsura3})
    F = parametric_katsura_system(3)
    rng = MersenneTwister(102)
    p0 = randn(rng, ComplexF64, 4)
    targets = [randn(rng, ComplexF64, 4) for _ in 1:10]
    starts = solutions(
        solve(fix_parameters(F, p0), TotalDegree(; seed = BENCH_SEED, show_progress = false), Serial()),
    )
    alg = Sweep(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, starts, p0, targets, alg, Serial())
end

function build_case(::Val{:subspace_move_intrinsic})
    F = quartic_surface_system()
    rng = MersenneTwister(103)
    L0 = rand_subspace(rng, 3; codim = 2)
    L1 = rand_subspace(rng, 3; codim = 2)
    starts = solutions(solve(F, L0, TotalDegree(; seed = BENCH_SEED, show_progress = false), Serial()))
    alg = Continuation(; coords = SubspaceCoords.INTRINSIC, seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, starts, L0, L1, alg, Serial())
end

function build_case(::Val{:subspace_move_extrinsic})
    F = quartic_surface_system()
    rng = MersenneTwister(103)
    L0 = rand_subspace(rng, 3; codim = 2)
    L1 = rand_subspace(rng, 3; codim = 2)
    starts = solutions(solve(F, L0, TotalDegree(; seed = BENCH_SEED, show_progress = false), Serial()))
    alg = Continuation(; coords = SubspaceCoords.EXTRINSIC, seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, starts, L0, L1, alg, Serial())
end

function build_case(::Val{:subspace_sweep_intrinsic})
    F = quartic_surface_system()
    rng = MersenneTwister(104)
    L0 = rand_subspace(rng, 3; codim = 2)
    targets = [rand_subspace(rng, 3; codim = 2) for _ in 1:5]
    starts = solutions(solve(F, L0, TotalDegree(; seed = BENCH_SEED, show_progress = false), Serial()))
    alg = Sweep(; coords = SubspaceCoords.INTRINSIC, seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, starts, L0, targets, alg, Serial())
end

function build_case(::Val{:monodromy_katsura3_serial})
    F = parametric_katsura_system(3)
    alg = Monodromy(; target_solutions_count = 8, seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:monodromy_toric_ed_serial})
    F = toric_ed_system()
    alg = Monodromy(; target_solutions_count = 21, seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:regeneration_sphere_plane})
    F = sphere_and_plane_system()
    alg = Regeneration(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:decomposition_sphere_plane})
    F = sphere_and_plane_system()
    regen = Regeneration(;
        endgame_options = EndgameOptions(;
            max_endgame_steps = 100,
            max_endgame_extended_steps = 100,
            singular_accuracy = 1.0e-10,
        ),
        show_progress = false,
    )
    alg = Decomposition(regen; seed = BENCH_SEED)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:certify_katsura4})
    F = katsura_system(4)
    res = solve(F, TotalDegree(; seed = BENCH_SEED, show_progress = false), Serial())
    alg = Certification(; show_progress = false)
    return () -> certify(F, res, alg, Serial())
end

function build_case(::Val{:certify_cyclic5})
    F = cyclic_system(5)
    res = solve(F, Polyhedral(; seed = BENCH_SEED, show_progress = false), Serial())
    alg = Certification(; show_progress = false)
    return () -> certify(F, res, alg, Serial())
end

function build_case(::Val{:polyhedral_cyclic5_threaded})
    F = cyclic_system(5; compile = CompileMode.INTERPRETED)
    alg = Polyhedral(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Threaded())
end

function build_case(::Val{:total_degree_katsura5_serial})
    F = katsura_system(5; compile = CompileMode.INTERPRETED)
    alg = TotalDegree(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Serial())
end

function build_case(::Val{:total_degree_katsura5_threaded})
    F = katsura_system(5; compile = CompileMode.INTERPRETED)
    alg = TotalDegree(; seed = BENCH_SEED, show_progress = false)
    return () -> solve(F, alg, Threaded())
end

const CATEGORIES = (
    standard = (
        :total_degree_katsura4_interpreted,
        :total_degree_katsura4_compiled,
        :polyhedral_cyclic5_interpreted,
        :polyhedral_cyclic5_compiled,
        :parameter_continuation_katsura4,
    ),
    sweeps = (
        :parameter_sweep_katsura3,
        :subspace_move_intrinsic,
        :subspace_move_extrinsic,
        :subspace_sweep_intrinsic,
    ),
    monodromy = (
        :monodromy_katsura3_serial,
        :monodromy_toric_ed_serial,
    ),
    geometry = (
        :regeneration_sphere_plane,
        :decomposition_sphere_plane,
    ),
    certification = (
        :certify_katsura4,
        :certify_cyclic5,
    ),
    scaling = (
        :polyhedral_cyclic5_threaded,
        :total_degree_katsura5_serial,
        :total_degree_katsura5_threaded,
    ),
)

function all_cases()::Vector{Tuple{Symbol, Symbol}}
    out = Tuple{Symbol, Symbol}[]
    for (cat, names) in pairs(CATEGORIES)
        for name in names
            push!(out, (name, cat))
        end
    end
    return out
end

function median_value(values::Vector{Float64})::Float64
    isempty(values) && return NaN
    sorted = sort(values)
    n = length(sorted)
    isodd(n) && return sorted[(n + 1) ÷ 2]
    return 0.5 * (sorted[n ÷ 2] + sorted[n ÷ 2 + 1])
end

function run_case(name::Symbol, category::Symbol, nsamples::Int)::SolveBenchmarkResult
    fn = build_case(Val(name))
    # Warmup outside timing to separate JIT compilation from steady-state runtime.
    warmup_res = fn()
    metrics = extract_metrics(warmup_res)
    samples = Vector{Float64}(undef, nsamples)
    for i in 1:nsamples
        t0 = time_ns()
        fn()
        samples[i] = (time_ns() - t0) * 1.0e-9
    end
    return SolveBenchmarkResult(
        string(name),
        string(category),
        median_value(samples),
        minimum(samples),
        samples,
        metrics,
        Threads.nthreads(),
    )
end

function json_escape(s::AbstractString)::String
    return replace(replace(s, "\\" => "\\\\"), "\"" => "\\\"")
end

function write_json(path::String, results::Vector{SolveBenchmarkResult})::Nothing
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"julia_version\": \"", VERSION, "\",")
        println(io, "  \"threads\": ", Threads.nthreads(), ",")
        println(io, "  \"benchmarks\": [")
        for (i, r) in enumerate(results)
            comma = i == length(results) ? "" : ","
            m = r.metrics
            samples_str = join((@sprintf("%.9f", s) for s in r.samples_s), ", ")
            println(io, "    {")
            println(io, "      \"name\": \"", json_escape(r.name), "\",")
            println(io, "      \"category\": \"", json_escape(r.category), "\",")
            println(io, "      \"median_s\": ", @sprintf("%.9f", r.median_s), ",")
            println(io, "      \"min_s\": ", @sprintf("%.9f", r.min_s), ",")
            println(io, "      \"samples_s\": [", samples_str, "],")
            println(io, "      \"accepted_steps\": ", m.accepted_steps, ",")
            println(io, "      \"rejected_steps\": ", m.rejected_steps, ",")
            println(io, "      \"total_steps\": ", m.total_steps, ",")
            println(io, "      \"has_steps\": ", m.has_steps ? "true" : "false", ",")
            println(io, "      \"npaths\": ", m.npaths, ",")
            println(io, "      \"nsolutions\": ", m.nsolutions, ",")
            println(io, "      \"threads\": ", r.threads)
            println(io, "    }", comma)
        end
        println(io, "  ]")
        println(io, "}")
    end
    return nothing
end

function write_toml(path::String, results::Vector{SolveBenchmarkResult})::Nothing
    data = Dict{String, Any}(
        "julia_version" => string(VERSION),
        "threads" => Threads.nthreads(),
        "benchmarks" => [
            Dict{String, Any}(
                "name" => r.name,
                "category" => r.category,
                "median_s" => r.median_s,
                "min_s" => r.min_s,
                "samples_s" => r.samples_s,
                "accepted_steps" => r.metrics.accepted_steps,
                "rejected_steps" => r.metrics.rejected_steps,
                "total_steps" => r.metrics.total_steps,
                "has_steps" => r.metrics.has_steps,
                "npaths" => r.metrics.npaths,
                "nsolutions" => r.metrics.nsolutions,
                "threads" => r.threads,
            ) for r in results
        ],
    )
    open(path, "w") do io
        TOML.print(io, data)
    end
    return nothing
end

function print_table(results::Vector{SolveBenchmarkResult})::Nothing
    width = max(12, maximum(r -> length(r.name), results; init = 12))
    println(
        rpad("benchmark", width), " | ",
        lpad("median (ms)", 11), " | ",
        lpad("min (ms)", 10), " | ",
        lpad("steps (acc/rej)", 17), " | ",
        lpad("paths", 6), " | ",
        lpad("sols", 5),
    )
    println("-"^(width + 64))
    for r in results
        m = r.metrics
        step_str = m.has_steps ? "$(m.total_steps) ($(m.accepted_steps)/$(m.rejected_steps))" : "-"
        println(
            rpad(r.name, width), " | ",
            lpad(@sprintf("%.2f", r.median_s * 1.0e3), 11), " | ",
            lpad(@sprintf("%.2f", r.min_s * 1.0e3), 10), " | ",
            lpad(step_str, 17), " | ",
            lpad(string(m.npaths), 6), " | ",
            lpad(string(m.nsolutions), 5),
        )
    end
    return nothing
end

function parse_args(args::Vector{String})
    nsamples = 5
    output_json = normpath(joinpath(@__DIR__, "..", "solve_benchmarks_output.json"))
    output_toml = ""
    list_only = false
    filters = Symbol[]

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--samples"
            i += 1
            nsamples = parse(Int, args[i])
        elseif startswith(arg, "--samples=")
            nsamples = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--output" || arg == "--output-json"
            i += 1
            output_json = args[i]
        elseif startswith(arg, "--output=") || startswith(arg, "--output-json=")
            output_json = split(arg, '='; limit = 2)[2]
        elseif arg == "--output-toml"
            i += 1
            output_toml = args[i]
        elseif startswith(arg, "--output-toml=")
            output_toml = split(arg, '='; limit = 2)[2]
        elseif arg == "--cases"
            i += 1
            append!(filters, Symbol.(filter(!isempty, split(args[i], ','))))
        elseif startswith(arg, "--cases=")
            val = split(arg, '='; limit = 2)[2]
            append!(filters, Symbol.(filter(!isempty, split(val, ','))))
        elseif arg == "--list"
            list_only = true
        else
            push!(filters, Symbol(arg))
        end
        i += 1
    end
    nsamples > 0 || error("--samples must be positive")
    return (; nsamples, output_json, output_toml, list_only, filters)
end

function select_cases(filters::Vector{Symbol})::Vector{Tuple{Symbol, Symbol}}
    available = all_cases()
    isempty(filters) && return available
    by_name = Dict(name => cat for (name, cat) in available)
    selected = Tuple{Symbol, Symbol}[]
    seen = Set{Symbol}()
    for f in filters
        if haskey(CATEGORIES, f)
            for name in CATEGORIES[f]
                name in seen && continue
                push!(seen, name)
                push!(selected, (name, f))
            end
        elseif haskey(by_name, f)
            f in seen && continue
            push!(seen, f)
            push!(selected, (f, by_name[f]))
        else
            error(
                "unknown benchmark case or category $f; categories: ",
                join(keys(CATEGORIES), ", "),
            )
        end
    end
    return selected
end

function main(args::Vector{String})
    opts = parse_args(args)
    if opts.list_only
        for (cat, names) in pairs(CATEGORIES)
            println(cat, ":")
            for name in names
                println("  ", name)
            end
        end
        return nothing
    end

    cases = select_cases(opts.filters)
    println(
        "End-to-end solve benchmarks: Julia ", VERSION, ", -t ", Threads.nthreads(),
        ", ", opts.nsamples, " sample(s), ", length(cases), " case(s)",
    )
    println()

    results = SolveBenchmarkResult[]
    for (name, cat) in cases
        push!(results, run_case(name, cat, opts.nsamples))
    end

    print_table(results)
    if !isempty(opts.output_json)
        write_json(opts.output_json, results)
        println("\nwrote ", opts.output_json)
    end
    if !isempty(opts.output_toml)
        write_toml(opts.output_toml, results)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
