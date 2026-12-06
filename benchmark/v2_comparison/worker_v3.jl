# Isolated worker for HomotopyContinuation v3.
# Invoked in a dedicated subprocess by `compare_v2.jl`.

using DynamicPolynomials: @polyvar
using HomotopyContinuation
using HomotopyContinuationCertification: Certification, CertificationResult, certify, ncertified
using TOML: TOML

include(joinpath(@__DIR__, "workloads.jl"))
using .V2ComparisonWorkloads:
    ALL_CASES, SEED, cyclic_spec, katsura_spec, parameter_pair, parametric_katsura_spec

function parse_compile_mode(s::String)::CompileMode.T
    s == "interpreted" && return CompileMode.INTERPRETED
    s == "compiled" && return CompileMode.COMPILED
    s == "compiled_all" && return CompileMode.COMPILED_ALL
    error("unknown v3 compile mode: $s (expected interpreted, compiled, or compiled_all)")
end

executor() = Threads.nthreads() > 1 ? Threaded() : Serial()

struct Metrics
    accepted_steps::Int
    rejected_steps::Int
    total_steps::Int
    npaths::Int
    nsolutions::Int
    has_steps::Bool
end

function extract_metrics(res::Result)::Metrics
    prs = path_results(res)
    acc = sum(accepted_steps, prs; init = 0)
    rej = sum(rejected_steps, prs; init = 0)
    return Metrics(acc, rej, acc + rej, npaths(res), nsolutions(res), true)
end

function extract_metrics(res::MonodromyResult)::Metrics
    prs = path_results(res)
    acc = sum(accepted_steps, prs; init = 0)
    rej = sum(rejected_steps, prs; init = 0)
    return Metrics(acc, rej, acc + rej, length(prs), nsolutions(res), true)
end

function extract_metrics(cert::CertificationResult)::Metrics
    return Metrics(0, 0, 0, ncertified(cert), ncertified(cert), false)
end

function build_case(name::Symbol, mode::CompileMode.T)
    exec = executor()
    if name == :total_degree_katsura4
        eqs, vars = katsura_spec(4)
        F = System(eqs; variables = vars, compile = mode)
        alg = TotalDegree(; seed = SEED, show_progress = false)
        return () -> solve(F, alg, exec)
    elseif name == :total_degree_katsura5
        eqs, vars = katsura_spec(5)
        F = System(eqs; variables = vars, compile = mode)
        alg = TotalDegree(; seed = SEED, show_progress = false)
        return () -> solve(F, alg, exec)
    elseif name == :polyhedral_cyclic5
        eqs, vars = cyclic_spec(5)
        F = System(eqs; variables = vars, compile = mode)
        alg = Polyhedral(; seed = SEED, show_progress = false)
        return () -> solve(F, alg, exec)
    elseif name == :polyhedral_cyclic6
        eqs, vars = cyclic_spec(6)
        F = System(eqs; variables = vars, compile = mode)
        alg = Polyhedral(; seed = SEED, show_progress = false)
        return () -> solve(F, alg, exec)
    elseif name == :parameter_continuation_katsura4
        eqs, vars, params = parametric_katsura_spec(4)
        F = System(eqs; variables = vars, parameters = params, compile = mode)
        p0, p1 = parameter_pair(5, 101)
        starts = solutions(
            solve(fix_parameters(F, p0), TotalDegree(; seed = SEED, show_progress = false), exec),
        )
        alg = Continuation(; seed = SEED, show_progress = false)
        return () -> solve(F, starts, p0, p1, alg, exec)
    elseif name == :monodromy_katsura3
        eqs, vars, params = parametric_katsura_spec(3)
        F = System(eqs; variables = vars, parameters = params, compile = mode)
        alg = Monodromy(; target_solutions_count = 8, seed = SEED, show_progress = false)
        return () -> solve(F, alg, exec)
    elseif name == :certify_katsura4
        eqs, vars = katsura_spec(4)
        F = System(eqs; variables = vars, compile = mode)
        res = solve(F, TotalDegree(; seed = SEED, show_progress = false), exec)
        alg = Certification(; show_progress = false)
        return () -> certify(F, res, alg, exec)
    else
        error("unknown workload case: $name")
    end
end

function run_first_solve(name::Symbol, mode::CompileMode.T)
    t0 = time_ns()
    fn = build_case(name, mode)
    res = fn()
    elapsed = (time_ns() - t0) * 1.0e-9
    return elapsed, extract_metrics(res)
end

function median_value(values::Vector{Float64})::Float64
    isempty(values) && return NaN
    sorted = sort(values)
    n = length(sorted)
    isodd(n) && return sorted[(n + 1) ÷ 2]
    return 0.5 * (sorted[n ÷ 2] + sorted[n ÷ 2 + 1])
end

function parse_args(args::Vector{String})
    mode_str = "steady"
    compile_str = "interpreted"
    cases = Symbol[]
    samples = 5
    out = ""
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--mode"
            i += 1
            mode_str = args[i]
        elseif arg == "--compile"
            i += 1
            compile_str = args[i]
        elseif arg == "--case"
            i += 1
            push!(cases, Symbol(args[i]))
        elseif arg == "--cases"
            i += 1
            append!(cases, Symbol.(filter(!isempty, split(args[i], ','))))
        elseif arg == "--samples"
            i += 1
            samples = parse(Int, args[i])
        elseif arg == "--out"
            i += 1
            out = args[i]
        else
            error("unknown worker_v3 arg: $arg")
        end
        i += 1
    end
    isempty(cases) && append!(cases, ALL_CASES)
    isempty(out) && error("--out is required")
    return (; mode_str, compile = parse_compile_mode(compile_str), cases, samples, out)
end

function metrics_dict(m::Metrics)
    return Dict{String, Any}(
        "accepted_steps" => m.accepted_steps,
        "rejected_steps" => m.rejected_steps,
        "total_steps" => m.total_steps,
        "has_steps" => m.has_steps,
        "npaths" => m.npaths,
        "nsolutions" => m.nsolutions,
    )
end

function main(args::Vector{String})
    opts = parse_args(args)
    pkg_ver = string(pkgversion(HomotopyContinuation))
    if opts.mode_str == "ttfx"
        name = first(opts.cases)
        elapsed, m = run_first_solve(name, opts.compile)
        data = Dict{String, Any}(
            "side" => "v3",
            "hc_version" => pkg_ver,
            "julia_version" => string(VERSION),
            "threads" => Threads.nthreads(),
            "case" => string(name),
            "ttfx_s" => elapsed,
            "metrics" => metrics_dict(m),
        )
        open(opts.out, "w") do io
            TOML.print(io, data)
        end
    elseif opts.mode_str == "steady"
        entries = Dict{String, Any}[]
        for name in opts.cases
            fn = build_case(name, opts.compile)
            warmup = fn()
            m = extract_metrics(warmup)
            samples = Vector{Float64}(undef, opts.samples)
            for k in 1:opts.samples
                t0 = time_ns()
                fn()
                samples[k] = (time_ns() - t0) * 1.0e-9
            end
            push!(
                entries,
                Dict{String, Any}(
                    "name" => string(name),
                    "median_s" => median_value(samples),
                    "min_s" => minimum(samples),
                    "samples_s" => samples,
                    "metrics" => metrics_dict(m),
                ),
            )
        end
        data = Dict{String, Any}(
            "side" => "v3",
            "hc_version" => pkg_ver,
            "julia_version" => string(VERSION),
            "threads" => Threads.nthreads(),
            "cases" => entries,
        )
        open(opts.out, "w") do io
            TOML.print(io, data)
        end
    else
        error("unknown --mode $(opts.mode_str)")
    end
    return nothing
end

main(ARGS)
