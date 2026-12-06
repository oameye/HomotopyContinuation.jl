# Isolated worker for HomotopyContinuation v2.
# Invoked in a dedicated subprocess by `compare_v2.jl`.

using DynamicPolynomials: @polyvar
using HomotopyContinuation
using TOML: TOML

include(joinpath(@__DIR__, "workloads.jl"))
using .V2ComparisonWorkloads:
    ALL_CASES, SEED, cyclic_spec, katsura_spec, parameter_pair, parametric_katsura_spec

function parse_compile_mode(s::String)::Symbol
    s == "mixed" && return :mixed
    s == "none" && return :none
    s == "all" && return :all
    error("unknown v2 compile mode: $s (expected mixed, none, or all)")
end

use_threading() = Threads.nthreads() > 1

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
    return Metrics(acc, rej, acc + rej, length(prs), nsolutions(res), true)
end

function extract_metrics(res::MonodromyResult)::Metrics
    prs = results(res)
    acc = sum(accepted_steps, prs; init = 0)
    rej = sum(rejected_steps, prs; init = 0)
    return Metrics(acc, rej, acc + rej, length(prs), nsolutions(res), true)
end

function extract_metrics(cert::CertificationResult)::Metrics
    return Metrics(0, 0, 0, ncertified(cert), ncertified(cert), false)
end

function build_case(name::Symbol, compile::Symbol)
    threading = use_threading()
    if name == :total_degree_katsura4
        eqs, vars = katsura_spec(4)
        F = System(eqs; variables = vars)
        return () -> solve(
            F;
            start_system = :total_degree,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
    elseif name == :total_degree_katsura5
        eqs, vars = katsura_spec(5)
        F = System(eqs; variables = vars)
        return () -> solve(
            F;
            start_system = :total_degree,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
    elseif name == :polyhedral_cyclic5
        eqs, vars = cyclic_spec(5)
        F = System(eqs; variables = vars)
        return () -> solve(
            F;
            start_system = :polyhedral,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
    elseif name == :polyhedral_cyclic6
        eqs, vars = cyclic_spec(6)
        F = System(eqs; variables = vars)
        return () -> solve(
            F;
            start_system = :polyhedral,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
    elseif name == :parameter_continuation_katsura4
        eqs, vars, params = parametric_katsura_spec(4)
        F = System(eqs; variables = vars, parameters = params)
        p0, p1 = parameter_pair(5, 101)
        starts = solutions(
            solve(
                F;
                target_parameters = p0,
                start_system = :total_degree,
                compile = compile,
                seed = SEED,
                show_progress = false,
                threading = threading,
            ),
        )
        return () -> solve(
            F, starts;
            start_parameters = p0,
            target_parameters = p1,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
    elseif name == :monodromy_katsura3
        eqs, vars, params = parametric_katsura_spec(3)
        F = System(eqs; variables = vars, parameters = params)
        return () -> monodromy_solve(
            F;
            target_solutions_count = 8,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
    elseif name == :certify_katsura4
        eqs, vars = katsura_spec(4)
        F = System(eqs; variables = vars)
        res = solve(
            F;
            start_system = :total_degree,
            compile = compile,
            seed = SEED,
            show_progress = false,
            threading = threading,
        )
        return () -> certify(F, res; show_progress = false, threading = threading)
    else
        error("unknown workload case: $name")
    end
end

function run_first_solve(name::Symbol, compile::Symbol)
    t0 = time_ns()
    fn = build_case(name, compile)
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
    compile_str = "mixed"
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
            error("unknown worker_v2 arg: $arg")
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
            "side" => "v2",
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
            "side" => "v2",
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
