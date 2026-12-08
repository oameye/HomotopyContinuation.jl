# Same-run base-vs-head comparison driver for end-to-end solve benchmarks.
#
# Runs `base` and `head` back-to-back (interleaved across repeats) in isolated
# temporary environments and separate Julia processes on the same machine, then
# reports elapsed time ratios alongside step-count deltas and solution counts.
#
# Usage:
#   julia --project=benchmark benchmark/runtime/compare.jl --base origin/main --head .
#   julia --project=benchmark benchmark/runtime/compare.jl --base HEAD~1 --head . --repeats 3 --samples 5 --threads 1
#   julia --project=benchmark benchmark/runtime/compare.jl --base . --head . --repeats 1 --samples 2 --cases standard

using Pkg: Pkg, PackageSpec
using Printf: @sprintf
using TOML: TOML

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const SOLVE_SCRIPT = joinpath(@__DIR__, "solve.jl")

struct CompareOptions
    base::String
    head::String
    repeats::Int
    samples::Int
    threads::Int
    cases::Vector{String}
    output_json::String
    output_md::String
    alert_threshold::Float64
    fail_threshold::Float64
    fail_on_regression::Bool
end

function parse_args(args::Vector{String})::CompareOptions
    base = "origin/main"
    head = REPO_ROOT
    repeats = 3
    samples = 5
    threads = 1
    cases = String[]
    output_json = normpath(joinpath(@__DIR__, "..", "compare_output.json"))
    output_md = normpath(joinpath(@__DIR__, "..", "compare_output.md"))
    alert_threshold = 1.3
    fail_threshold = 1.7
    fail_on_regression = false

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--base"
            i += 1
            base = args[i]
        elseif startswith(arg, "--base=")
            base = split(arg, '='; limit = 2)[2]
        elseif arg == "--head"
            i += 1
            head = args[i]
        elseif startswith(arg, "--head=")
            head = split(arg, '='; limit = 2)[2]
        elseif arg == "--repeats"
            i += 1
            repeats = parse(Int, args[i])
        elseif startswith(arg, "--repeats=")
            repeats = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--samples"
            i += 1
            samples = parse(Int, args[i])
        elseif startswith(arg, "--samples=")
            samples = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--threads"
            i += 1
            threads = parse(Int, args[i])
        elseif startswith(arg, "--threads=")
            threads = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--cases"
            i += 1
            append!(cases, filter(!isempty, split(args[i], ',')))
        elseif startswith(arg, "--cases=")
            val = split(arg, '='; limit = 2)[2]
            append!(cases, filter(!isempty, split(val, ',')))
        elseif arg == "--output-json"
            i += 1
            output_json = args[i]
        elseif startswith(arg, "--output-json=")
            output_json = split(arg, '='; limit = 2)[2]
        elseif arg == "--output-md"
            i += 1
            output_md = args[i]
        elseif startswith(arg, "--output-md=")
            output_md = split(arg, '='; limit = 2)[2]
        elseif arg == "--alert-threshold"
            i += 1
            alert_threshold = parse(Float64, args[i])
        elseif startswith(arg, "--alert-threshold=")
            alert_threshold = parse(Float64, split(arg, '='; limit = 2)[2])
        elseif arg == "--fail-threshold"
            i += 1
            fail_threshold = parse(Float64, args[i])
        elseif startswith(arg, "--fail-threshold=")
            fail_threshold = parse(Float64, split(arg, '='; limit = 2)[2])
        elseif arg == "--fail-on-regression"
            fail_on_regression = true
        else
            error("unknown argument: $arg")
        end
        i += 1
    end

    repeats > 0 || error("--repeats must be positive")
    samples > 0 || error("--samples must be positive")
    threads > 0 || error("--threads must be positive")
    return CompareOptions(
        base, head, repeats, samples, threads, cases,
        output_json, output_md, alert_threshold, fail_threshold, fail_on_regression,
    )
end

function resolve_checkout(spec::String, workdir::String, label::String)::Tuple{String, Bool}
    if isdir(spec)
        return (abspath(spec), false)
    end
    wt = joinpath(workdir, "wt_" * label)
    run(`git -C $(REPO_ROOT) worktree add --quiet --detach $(wt) $(spec)`)
    return (wt, true)
end

function cleanup_worktree(path::String)::Nothing
    run(ignorestatus(`git -C $(REPO_ROOT) worktree remove --force $(path)`))
    return nothing
end

function setup_isolated_env(checkout_dir::String, env_dir::String)::Nothing
    mkpath(env_dir)
    # Build a clean Project.toml with only the benchmark dependencies, then
    # develop the target checkout's packages so no repository manifest is touched.
    bench_proj = joinpath(REPO_ROOT, "benchmark", "Project.toml")
    proj = TOML.parsefile(bench_proj)
    delete!(proj, "sources")
    open(joinpath(env_dir, "Project.toml"), "w") do io
        TOML.print(io, proj)
    end
    cert_dir = joinpath(checkout_dir, "lib", "HomotopyContinuationCertification")
    specs = if isdir(cert_dir)
        "PackageSpec[PackageSpec(path=$(repr(checkout_dir))), PackageSpec(path=$(repr(cert_dir)))]"
    else
        "PackageSpec[PackageSpec(path=$(repr(checkout_dir)))]"
    end
    setup_code = "using Pkg; Pkg.develop($(specs)); Pkg.instantiate()"
    cmd = `$(Base.julia_cmd()) --project=$(env_dir) -e $(setup_code)`
    run(cmd)
    return nothing
end

function run_solve_subprocess(
        env_dir::String, toml_out::String, opts::CompareOptions,
    )::Dict{String, Dict{String, Any}}
    cmd_args = String[
        "--samples", string(opts.samples),
        "--output-json", "",
        "--output-toml", toml_out,
    ]
    if !isempty(opts.cases)
        push!(cmd_args, "--cases", join(opts.cases, ","))
    end
    cmd = `$(Base.julia_cmd()) --project=$(env_dir) -t $(opts.threads) --gcthreads=1 $(SOLVE_SCRIPT) $(cmd_args)`
    io = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
    if !success(proc)
        println(stderr, String(take!(io)))
        error("benchmark subprocess failed in environment $env_dir")
    end
    parsed = TOML.parsefile(toml_out)
    by_name = Dict{String, Dict{String, Any}}()
    for entry in parsed["benchmarks"]
        by_name[entry["name"]] = entry
    end
    return by_name
end

function median_value(values::Vector{Float64})::Float64
    isempty(values) && return NaN
    sorted = sort(values)
    n = length(sorted)
    isodd(n) && return sorted[(n + 1) ÷ 2]
    return 0.5 * (sorted[n ÷ 2] + sorted[n ÷ 2 + 1])
end

struct ComparisonRow
    name::String
    category::String
    base_median_s::Float64
    head_median_s::Float64
    ratio::Float64
    base_steps::Int
    head_steps::Int
    has_steps::Bool
    base_sols::Int
    head_sols::Int
    base_samples_s::Vector{Float64}
    head_samples_s::Vector{Float64}
end

function aggregate_rows(
        case_order::Vector{String},
        base_runs::Vector{Dict{String, Dict{String, Any}}},
        head_runs::Vector{Dict{String, Dict{String, Any}}},
    )::Vector{ComparisonRow}
    rows = ComparisonRow[]
    for name in case_order
        base_samples = Float64[]
        head_samples = Float64[]
        for r in base_runs
            append!(base_samples, Float64.(r[name]["samples_s"]))
        end
        for r in head_runs
            append!(head_samples, Float64.(r[name]["samples_s"]))
        end
        b0 = first(base_runs)[name]
        h0 = first(head_runs)[name]
        bm = median_value(base_samples)
        hm = median_value(head_samples)
        ratio = bm > 0 ? hm / bm : NaN
        push!(
            rows,
            ComparisonRow(
                name,
                string(h0["category"]),
                bm,
                hm,
                ratio,
                Int(b0["total_steps"]),
                Int(h0["total_steps"]),
                Bool(h0["has_steps"]),
                Int(b0["nsolutions"]),
                Int(h0["nsolutions"]),
                base_samples,
                head_samples,
            ),
        )
    end
    return rows
end

function format_markdown(rows::Vector{ComparisonRow}, opts::CompareOptions)::String
    io = IOBuffer()
    println(
        io, "### Same-Run End-to-End Solve Benchmark Comparison (`",
        opts.base, "` vs `", opts.head, "`)",
    )
    println(io)
    println(
        io, "Julia `", VERSION, "`, `-t ", opts.threads, "`, ",
        opts.repeats, " interleaved round(s) x ", opts.samples, " sample(s).",
    )
    println(io)
    println(io, "| Benchmark | Base (ms) | Head (ms) | Ratio | Base steps | Head steps | Δsteps | Sols (base/head) | Status |")
    println(io, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in rows
        b_ms = @sprintf("%.2f", r.base_median_s * 1.0e3)
        h_ms = @sprintf("%.2f", r.head_median_s * 1.0e3)
        rat = @sprintf("%.3fx", r.ratio)
        b_st = r.has_steps ? string(r.base_steps) : "-"
        h_st = r.has_steps ? string(r.head_steps) : "-"
        d_st = if !r.has_steps
            "-"
        else
            d = r.head_steps - r.base_steps
            d > 0 ? "+$d" : string(d)
        end
        sol_str = "$(r.base_sols)/$(r.head_sols)"
        status = if r.base_sols != r.head_sols
            "SOL_MISMATCH"
        elseif !isfinite(r.ratio) || r.ratio >= opts.fail_threshold
            "FAIL"
        elseif r.ratio >= opts.alert_threshold
            "WARN"
        else
            "OK"
        end
        println(
            io, "| `", r.name, "` | ", b_ms, " | ", h_ms, " | ", rat, " | ",
            b_st, " | ", h_st, " | ", d_st, " | ", sol_str, " | ", status, " |",
        )
    end
    return String(take!(io))
end

function json_escape(s::AbstractString)::String
    return replace(replace(s, "\\" => "\\\\"), "\"" => "\\\"")
end

function write_json(path::String, rows::Vector{ComparisonRow}, opts::CompareOptions)::Nothing
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"julia_version\": \"", VERSION, "\",")
        println(io, "  \"base\": \"", json_escape(opts.base), "\",")
        println(io, "  \"head\": \"", json_escape(opts.head), "\",")
        println(io, "  \"threads\": ", opts.threads, ",")
        println(io, "  \"repeats\": ", opts.repeats, ",")
        println(io, "  \"samples\": ", opts.samples, ",")
        println(io, "  \"alert_threshold\": ", opts.alert_threshold, ",")
        println(io, "  \"fail_threshold\": ", opts.fail_threshold, ",")
        println(io, "  \"results\": [")
        for (i, r) in enumerate(rows)
            comma = i == length(rows) ? "" : ","
            println(io, "    {")
            println(io, "      \"name\": \"", json_escape(r.name), "\",")
            println(io, "      \"category\": \"", json_escape(r.category), "\",")
            println(io, "      \"base_median_s\": ", isfinite(r.base_median_s) ? @sprintf("%.9f", r.base_median_s) : "null", ",")
            println(io, "      \"head_median_s\": ", isfinite(r.head_median_s) ? @sprintf("%.9f", r.head_median_s) : "null", ",")
            println(io, "      \"ratio\": ", isfinite(r.ratio) ? @sprintf("%.6f", r.ratio) : "null", ",")
            println(io, "      \"base_steps\": ", r.base_steps, ",")
            println(io, "      \"head_steps\": ", r.head_steps, ",")
            println(io, "      \"delta_steps\": ", r.head_steps - r.base_steps, ",")
            println(io, "      \"has_steps\": ", r.has_steps ? "true" : "false", ",")
            println(io, "      \"base_solutions\": ", r.base_sols, ",")
            println(io, "      \"head_solutions\": ", r.head_sols)
            println(io, "    }", comma)
        end
        println(io, "  ]")
        println(io, "}")
    end
    return nothing
end

function main(args::Vector{String})
    opts = parse_args(args)
    workdir = mktempdir(; prefix = "hc_bench_compare_")
    base_dir = ""
    head_dir = ""
    base_is_wt = false
    head_is_wt = false
    try
        base_dir, base_is_wt = resolve_checkout(opts.base, workdir, "base")
        head_dir, head_is_wt = resolve_checkout(opts.head, workdir, "head")

        env_base = joinpath(workdir, "env_base")
        env_head = joinpath(workdir, "env_head")
        println("Setting up isolated base environment (", opts.base, ")...")
        setup_isolated_env(base_dir, env_base)
        println("Setting up isolated head environment (", opts.head, ")...")
        setup_isolated_env(head_dir, env_head)

        base_runs = Dict{String, Dict{String, Any}}[]
        head_runs = Dict{String, Dict{String, Any}}[]
        case_order = String[]

        for r in 1:opts.repeats
            println("Round ", r, "/", opts.repeats, "...")
            b_toml = joinpath(workdir, "base_$(r).toml")
            h_toml = joinpath(workdir, "head_$(r).toml")
            if isodd(r)
                b_res = run_solve_subprocess(env_base, b_toml, opts)
                h_res = run_solve_subprocess(env_head, h_toml, opts)
            else
                h_res = run_solve_subprocess(env_head, h_toml, opts)
                b_res = run_solve_subprocess(env_base, b_toml, opts)
            end
            if isempty(case_order)
                parsed = TOML.parsefile(h_toml)
                for entry in parsed["benchmarks"]
                    push!(case_order, entry["name"])
                end
            end
            push!(base_runs, b_res)
            push!(head_runs, h_res)
        end

        rows = aggregate_rows(case_order, base_runs, head_runs)
        md = format_markdown(rows, opts)
        println()
        println(md)

        if !isempty(opts.output_md)
            write(opts.output_md, md)
            println("wrote ", opts.output_md)
        end
        if !isempty(opts.output_json)
            write_json(opts.output_json, rows, opts)
            println("wrote ", opts.output_json)
        end

        if opts.fail_on_regression
            bad = filter(
                r -> r.base_sols != r.head_sols || !isfinite(r.ratio) || r.ratio >= opts.fail_threshold,
                rows,
            )
            if !isempty(bad)
                println(
                    stderr, "Regression or solution mismatch detected in ",
                    length(bad), " benchmark(s): ",
                    join((r.name for r in bad), ", "),
                )
                exit(1)
            end
        end
    finally
        base_is_wt && cleanup_worktree(base_dir)
        head_is_wt && cleanup_worktree(head_dir)
        rm(workdir; recursive = true, force = true)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
