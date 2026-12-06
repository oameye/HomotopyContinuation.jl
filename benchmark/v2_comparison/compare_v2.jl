# Isolated v2 vs v3 differential benchmark harness.
#
# HomotopyContinuation v2 and v3 share the same package name and UUID, so they
# cannot be loaded into one Julia environment or process. This driver builds
# two isolated temporary environments, executes `worker_v2.jl` and
# `worker_v3.jl` in separate Julia processes, and compares first-solve latency
# (TTFX), steady-state runtime, step counts, and solution counts.
#
# Usage:
#   julia --project=benchmark benchmark/v2_comparison/compare_v2.jl
#   julia --project=benchmark benchmark/v2_comparison/compare_v2.jl --v2-source git:upstream/main --samples 3
#   julia --project=benchmark benchmark/v2_comparison/compare_v2.jl --v2-source registry --cases total_degree_katsura4,polyhedral_cyclic5
#   julia --project=benchmark benchmark/v2_comparison/compare_v2.jl --only v3 --samples 2 --cases total_degree_katsura4

using Printf: @sprintf
using TOML: TOML

include(joinpath(@__DIR__, "workloads.jl"))
using .V2ComparisonWorkloads: ALL_CASES

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const WORKER_V2 = joinpath(@__DIR__, "worker_v2.jl")
const WORKER_V3 = joinpath(@__DIR__, "worker_v3.jl")

struct HarnessOptions
    v2_source::String
    v3_source::String
    only::String
    v2_compile::String
    v3_compile::String
    samples::Int
    ttfx_repeats::Int
    threads::Int
    cases::Vector{Symbol}
    output_json::String
    output_md::String
end

function parse_args(args::Vector{String})::HarnessOptions
    v2_source = "auto"
    v3_source = REPO_ROOT
    only = "both"
    v2_compile = "mixed"
    v3_compile = "interpreted"
    samples = 5
    ttfx_repeats = 1
    threads = 1
    cases = Symbol[]
    output_json = normpath(joinpath(@__DIR__, "..", "v2_comparison_output.json"))
    output_md = normpath(joinpath(@__DIR__, "..", "v2_comparison_output.md"))

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--v2-source"
            i += 1
            v2_source = args[i]
        elseif startswith(arg, "--v2-source=")
            v2_source = split(arg, '='; limit = 2)[2]
        elseif arg == "--v3-source"
            i += 1
            v3_source = args[i]
        elseif startswith(arg, "--v3-source=")
            v3_source = split(arg, '='; limit = 2)[2]
        elseif arg == "--only"
            i += 1
            only = args[i]
        elseif startswith(arg, "--only=")
            only = split(arg, '='; limit = 2)[2]
        elseif arg == "--v2-compile"
            i += 1
            v2_compile = args[i]
        elseif startswith(arg, "--v2-compile=")
            v2_compile = split(arg, '='; limit = 2)[2]
        elseif arg == "--v3-compile"
            i += 1
            v3_compile = args[i]
        elseif startswith(arg, "--v3-compile=")
            v3_compile = split(arg, '='; limit = 2)[2]
        elseif arg == "--samples"
            i += 1
            samples = parse(Int, args[i])
        elseif startswith(arg, "--samples=")
            samples = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--ttfx-repeats"
            i += 1
            ttfx_repeats = parse(Int, args[i])
        elseif startswith(arg, "--ttfx-repeats=")
            ttfx_repeats = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--threads"
            i += 1
            threads = parse(Int, args[i])
        elseif startswith(arg, "--threads=")
            threads = parse(Int, split(arg, '='; limit = 2)[2])
        elseif arg == "--cases"
            i += 1
            append!(cases, Symbol.(filter(!isempty, split(args[i], ','))))
        elseif startswith(arg, "--cases=")
            val = split(arg, '='; limit = 2)[2]
            append!(cases, Symbol.(filter(!isempty, split(val, ','))))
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
        else
            error("unknown argument: $arg")
        end
        i += 1
    end

    only in ("both", "v2", "v3") || error("--only must be both, v2, or v3")
    samples > 0 || error("--samples must be positive")
    ttfx_repeats >= 0 || error("--ttfx-repeats must be non-negative")
    threads > 0 || error("--threads must be positive")
    if isempty(cases)
        append!(cases, ALL_CASES)
    else
        known = Set(ALL_CASES)
        for c in cases
            c in known || error("unknown case $c; known: $(join(ALL_CASES, ", "))")
        end
    end

    return HarnessOptions(
        v2_source, v3_source, only, v2_compile, v3_compile,
        samples, ttfx_repeats, threads, cases, output_json, output_md,
    )
end

function git_ref_exists(ref::String)::Bool
    proc = run(
        pipeline(
            ignorestatus(`git -C $(REPO_ROOT) rev-parse --verify --quiet $(ref)`),
            stdout = devnull, stderr = devnull,
        ),
    )
    return success(proc)
end

function resolve_v2_source(spec::String)::String
    if spec != "auto"
        return spec
    end
    if git_ref_exists("upstream/main")
        io = IOBuffer()
        proc = run(
            pipeline(
                ignorestatus(`git -C $(REPO_ROOT) show upstream/main:Project.toml`),
                stdout = io, stderr = devnull,
            ),
        )
        if success(proc)
            proj = TOML.parse(String(take!(io)))
            ver = string(get(proj, "version", ""))
            startswith(ver, "2.") && return "git:upstream/main"
        end
    end
    return "registry"
end

function setup_v2_env(source::String, workdir::String)::Tuple{String, String}
    env_dir = joinpath(workdir, "env_v2")
    mkpath(env_dir)
    wt_dir = ""
    if source == "registry"
        setup = """
        using Pkg
        Pkg.add([
            PackageSpec(name="HomotopyContinuation", version="2"),
            PackageSpec(name="DynamicPolynomials"),
            PackageSpec(name="Random"),
            PackageSpec(name="TOML"),
        ])
        Pkg.precompile()
        """
    elseif startswith(source, "git:")
        ref = source[5:end]
        wt_dir = joinpath(workdir, "wt_v2")
        run(`git -C $(REPO_ROOT) worktree add --quiet --detach $(wt_dir) $(ref)`)
        setup = """
        using Pkg
        Pkg.develop(PackageSpec(path=$(repr(wt_dir))))
        Pkg.add([
            PackageSpec(name="DynamicPolynomials"),
            PackageSpec(name="Random"),
            PackageSpec(name="TOML"),
        ])
        Pkg.instantiate()
        Pkg.precompile()
        """
    elseif startswith(source, "path:")
        dir = abspath(source[6:end])
        isdir(dir) || error("v2 path does not exist: $dir")
        setup = """
        using Pkg
        Pkg.develop(PackageSpec(path=$(repr(dir))))
        Pkg.add([
            PackageSpec(name="DynamicPolynomials"),
            PackageSpec(name="Random"),
            PackageSpec(name="TOML"),
        ])
        Pkg.instantiate()
        Pkg.precompile()
        """
    elseif isdir(source)
        dir = abspath(source)
        setup = """
        using Pkg
        Pkg.develop(PackageSpec(path=$(repr(dir))))
        Pkg.add([
            PackageSpec(name="DynamicPolynomials"),
            PackageSpec(name="Random"),
            PackageSpec(name="TOML"),
        ])
        Pkg.instantiate()
        Pkg.precompile()
        """
    else
        error("unsupported --v2-source: $source (use auto, registry, git:<ref>, or path:<dir>)")
    end
    run(`$(Base.julia_cmd()) --project=$(env_dir) -e $(setup)`)
    return (env_dir, wt_dir)
end

function setup_v3_env(source::String, workdir::String)::Tuple{String, String}
    env_dir = joinpath(workdir, "env_v3")
    mkpath(env_dir)
    wt_dir = ""
    checkout = if isdir(source)
        abspath(source)
    else
        wt_dir = joinpath(workdir, "wt_v3")
        run(`git -C $(REPO_ROOT) worktree add --quiet --detach $(wt_dir) $(source)`)
        wt_dir
    end
    cert_dir = joinpath(checkout, "lib", "HomotopyContinuationCertification")
    proj = Dict{String, Any}(
        "deps" => Dict{String, Any}(
            "DynamicPolynomials" => "7c1d4256-1411-5781-91ec-d7bc3513ac07",
            "HomotopyContinuation" => "f213a82b-91d6-5c5d-acf7-10f1c761b327",
            "HomotopyContinuationCertification" => "c5a0faa6-2749-4b24-8533-d01374868c85",
            "Random" => "9a3f8284-a2c9-5f02-9a11-845980a1fd5c",
            "TOML" => "fa267f1f-6049-4f14-aa54-33bafae1ed76",
        ),
    )
    open(joinpath(env_dir, "Project.toml"), "w") do io
        TOML.print(io, proj)
    end
    setup = """
    using Pkg
    Pkg.develop([
        PackageSpec(path=$(repr(checkout))),
        PackageSpec(path=$(repr(cert_dir))),
    ])
    Pkg.instantiate()
    Pkg.precompile()
    """
    run(`$(Base.julia_cmd()) --project=$(env_dir) -e $(setup)`)
    return (env_dir, wt_dir)
end

function median_value(values::Vector{Float64})::Float64
    isempty(values) && return NaN
    sorted = sort(values)
    n = length(sorted)
    isodd(n) && return sorted[(n + 1) ÷ 2]
    return 0.5 * (sorted[n ÷ 2] + sorted[n ÷ 2 + 1])
end

struct SideCaseResult
    name::String
    ttfx_s::Float64
    steady_median_s::Float64
    steady_min_s::Float64
    total_steps::Int
    accepted_steps::Int
    rejected_steps::Int
    has_steps::Bool
    nsolutions::Int
    npaths::Int
end

struct SideSummary
    side::String
    hc_version::String
    compile_mode::String
    cases::Dict{String, SideCaseResult}
end

function run_worker(
        worker_script::String, env_dir::String, compile_mode::String,
        opts::HarnessOptions, workdir::String, side::String,
    )::SideSummary
    ttfx_by_case = Dict{String, Vector{Float64}}()
    for c in opts.cases
        ttfx_by_case[string(c)] = Float64[]
        for r in 1:opts.ttfx_repeats
            out_toml = joinpath(workdir, "$(side)_ttfx_$(c)_$(r).toml")
            cmd = `$(Base.julia_cmd()) --project=$(env_dir) -t $(opts.threads) --gcthreads=1 $(worker_script) --mode ttfx --compile $(compile_mode) --case $(c) --out $(out_toml)`
            run(cmd)
            parsed = TOML.parsefile(out_toml)
            push!(ttfx_by_case[string(c)], Float64(parsed["ttfx_s"]))
        end
    end

    steady_toml = joinpath(workdir, "$(side)_steady.toml")
    cases_csv = join(string.(opts.cases), ",")
    cmd = `$(Base.julia_cmd()) --project=$(env_dir) -t $(opts.threads) --gcthreads=1 $(worker_script) --mode steady --compile $(compile_mode) --cases $(cases_csv) --samples $(opts.samples) --out $(steady_toml)`
    run(cmd)
    parsed = TOML.parsefile(steady_toml)
    hc_version = string(parsed["hc_version"])

    results = Dict{String, SideCaseResult}()
    for entry in parsed["cases"]
        name = string(entry["name"])
        m = entry["metrics"]
        results[name] = SideCaseResult(
            name,
            median_value(ttfx_by_case[name]),
            Float64(entry["median_s"]),
            Float64(entry["min_s"]),
            Int(m["total_steps"]),
            Int(m["accepted_steps"]),
            Int(m["rejected_steps"]),
            Bool(m["has_steps"]),
            Int(m["nsolutions"]),
            Int(m["npaths"]),
        )
    end
    return SideSummary(side, hc_version, compile_mode, results)
end

fmt_s(x::Float64) = isnan(x) ? "-" : @sprintf("%.3f", x)
fmt_ms(x::Float64) = isnan(x) ? "-" : @sprintf("%.2f", x * 1.0e3)
fmt_speedup(v2::Float64, v3::Float64) =
    (isnan(v2) || isnan(v3) || v3 <= 0) ? "-" : @sprintf("%.2fx", v2 / v3)

empty_summary(side::String) = SideSummary(side, "", "", Dict{String, SideCaseResult}())

function format_markdown(
        case_names::Vector{String},
        v2::SideSummary,
        v3::SideSummary,
        opts::HarnessOptions,
    )::String
    io = IOBuffer()
    v2_label = isempty(v2.hc_version) ? "n/a" : "v$(v2.hc_version) (`$(v2.compile_mode)`)"
    v3_label = isempty(v3.hc_version) ? "n/a" : "v$(v3.hc_version) (`$(v3.compile_mode)`)"
    println(io, "### Isolated v2 vs v3 Differential Benchmark")
    println(io)
    println(
        io, "Julia `", VERSION, "`, `-t ", opts.threads, "`, v2: ", v2_label,
        ", v3: ", v3_label, ", ", opts.samples, " steady sample(s), ",
        opts.ttfx_repeats, " TTFX sample(s).",
    )
    println(io)
    println(
        io,
        "| Workload | v2 TTFX (s) | v3 TTFX (s) | TTFX v2/v3 | v2 steady (ms) | v3 steady (ms) | Steady v2/v3 | Steps (v2/v3) | Sols (v2/v3) |",
    )
    println(io, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in case_names
        has2 = haskey(v2.cases, name)
        has3 = haskey(v3.cases, name)
        t2 = has2 ? v2.cases[name].ttfx_s : NaN
        t3 = has3 ? v3.cases[name].ttfx_s : NaN
        s2 = has2 ? v2.cases[name].steady_median_s : NaN
        s3 = has3 ? v3.cases[name].steady_median_s : NaN
        steps_str = string(
            has2 && v2.cases[name].has_steps ? string(v2.cases[name].total_steps) : "-",
            " / ",
            has3 && v3.cases[name].has_steps ? string(v3.cases[name].total_steps) : "-",
        )
        sols_str = string(
            has2 ? string(v2.cases[name].nsolutions) : "-",
            " / ",
            has3 ? string(v3.cases[name].nsolutions) : "-",
        )
        println(
            io, "| `", name, "` | ",
            fmt_s(t2), " | ", fmt_s(t3), " | ", fmt_speedup(t2, t3), " | ",
            fmt_ms(s2), " | ", fmt_ms(s3), " | ", fmt_speedup(s2, s3), " | ",
            steps_str, " | ", sols_str, " |",
        )
    end
    return String(take!(io))
end

function json_num(x::Float64)::String
    return isfinite(x) ? @sprintf("%.9f", x) : "null"
end

function write_json(
        path::String,
        case_names::Vector{String},
        v2::SideSummary,
        v3::SideSummary,
        opts::HarnessOptions,
    )::Nothing
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"julia_version\": \"", VERSION, "\",")
        println(io, "  \"threads\": ", opts.threads, ",")
        println(io, "  \"v2_version\": \"", v2.hc_version, "\",")
        println(io, "  \"v3_version\": \"", v3.hc_version, "\",")
        println(io, "  \"v2_compile\": \"", opts.v2_compile, "\",")
        println(io, "  \"v3_compile\": \"", opts.v3_compile, "\",")
        println(io, "  \"workloads\": [")
        for (i, name) in enumerate(case_names)
            comma = i == length(case_names) ? "" : ","
            has2 = haskey(v2.cases, name)
            has3 = haskey(v3.cases, name)
            println(io, "    {")
            println(io, "      \"name\": \"", name, "\",")
            println(io, "      \"v2_ttfx_s\": ", json_num(has2 ? v2.cases[name].ttfx_s : NaN), ",")
            println(io, "      \"v3_ttfx_s\": ", json_num(has3 ? v3.cases[name].ttfx_s : NaN), ",")
            println(io, "      \"v2_steady_s\": ", json_num(has2 ? v2.cases[name].steady_median_s : NaN), ",")
            println(io, "      \"v3_steady_s\": ", json_num(has3 ? v3.cases[name].steady_median_s : NaN), ",")
            println(io, "      \"v2_steps\": ", has2 ? v2.cases[name].total_steps : 0, ",")
            println(io, "      \"v3_steps\": ", has3 ? v3.cases[name].total_steps : 0, ",")
            println(io, "      \"v2_solutions\": ", has2 ? v2.cases[name].nsolutions : -1, ",")
            println(io, "      \"v3_solutions\": ", has3 ? v3.cases[name].nsolutions : -1)
            println(io, "    }", comma)
        end
        println(io, "  ]")
        println(io, "}")
    end
    return nothing
end

function cleanup_worktree(path::String)::Nothing
    isempty(path) && return nothing
    run(ignorestatus(`git -C $(REPO_ROOT) worktree remove --force $(path)`))
    return nothing
end

function main(args::Vector{String})
    opts = parse_args(args)
    workdir = mktempdir(; prefix = "hc_v2_compare_")
    wt_v2 = ""
    wt_v3 = ""
    try
        v2_summary = empty_summary("v2")
        v3_summary = empty_summary("v3")

        if opts.only in ("both", "v2")
            src = resolve_v2_source(opts.v2_source)
            println("Setting up isolated v2 environment (", src, ")...")
            env_v2, wt_v2 = setup_v2_env(src, workdir)
            println("Running v2 workloads in isolated subprocesses...")
            v2_summary = run_worker(WORKER_V2, env_v2, opts.v2_compile, opts, workdir, "v2")
        end

        if opts.only in ("both", "v3")
            println("Setting up isolated v3 environment (", opts.v3_source, ")...")
            env_v3, wt_v3 = setup_v3_env(opts.v3_source, workdir)
            println("Running v3 workloads in isolated subprocesses...")
            v3_summary = run_worker(WORKER_V3, env_v3, opts.v3_compile, opts, workdir, "v3")
        end

        case_names = string.(opts.cases)
        md = format_markdown(case_names, v2_summary, v3_summary, opts)
        println()
        println(md)

        if !isempty(opts.output_md)
            write(opts.output_md, md)
            println("wrote ", opts.output_md)
        end
        if !isempty(opts.output_json)
            write_json(opts.output_json, case_names, v2_summary, v3_summary, opts)
            println("wrote ", opts.output_json)
        end
    finally
        cleanup_worktree(wt_v2)
        cleanup_worktree(wt_v3)
        rm(workdir; recursive = true, force = true)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
