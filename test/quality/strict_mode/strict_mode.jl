using Test
using JET: JET
using HomotopyContinuation
using StrictMode: StrictMode
using StrictModeTest

include(joinpath(@__DIR__, "..", "..", "..", "workloads", "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "exemptions.jl"))

const HC = HomotopyContinuation
const PACKAGE = (HC, HC.ModelKit)

for workload in Workloads.workloads()
    @info "StrictMode workload" workload
    Workloads.run(Val(workload))
end

const SPECIALIZATIONS = compiled_specializations(PACKAGE)

# Negative control: verify StrictModeTest proofs actually catch allocation,
# type instability, and boxing in an isolated local module without touching HC.
module StrictModeNegativeControl
    clean_kernel(x::Float64, y::Float64) = x * y + 1.0
    alloc_kernel(n::Int) = zeros(Float64, n)
    unstable_kernel(r::Base.RefValue{Any}) = r[]
    boxing_kernel(r::Base.RefValue{Any}) = r[] + 1.0
end

@testset "StrictMode negative controls" begin
    clean = StrictModeTest.proof_findings(
        StrictModeNegativeControl.clean_kernel, (Float64, Float64);
        guarantees = (:typestable, :noalloc, :noboxing, :trim_compatible),
    )
    @test all(f -> f.status !== :fail, clean)

    alloc = StrictModeTest.proof_findings(
        StrictModeNegativeControl.alloc_kernel, (Int,);
        guarantees = (:noalloc,),
    )
    @test any(f -> f.guarantee === :noalloc && f.status === :fail, alloc)

    unstable = StrictModeTest.proof_findings(
        StrictModeNegativeControl.unstable_kernel, (Base.RefValue{Any},);
        guarantees = (:typestable,),
    )
    @test any(f -> f.guarantee === :typestable && f.status === :fail, unstable)

    boxing = StrictModeTest.proof_findings(
        StrictModeNegativeControl.boxing_kernel, (Base.RefValue{Any},);
        guarantees = (:noboxing,),
    )
    @test any(f -> f.guarantee === :noboxing && f.status === :fail, boxing)
end

# A specialization that always throws infers `Union{}`, the exact type of a call that
# never returns. Dispatch is accepted when JET charges all of it to `EXEMPTIONS`.
# A callable struct has no instance to analyse it by; `test/quality/jet.jl` covers it.
function typestable_failures(mi)
    f = mi.specTypes.parameters[1]
    isdefined(f, :instance) || return StrictMode.StrictFinding[]
    types = Tuple(mi.specTypes.parameters[2:end])
    findings = StrictModeTest.proof_findings(f.instance, types; guarantees = (:typestable,))
    return filter(findings) do finding
        finding.status === :fail || return false
        startswith(finding.reason, "return type Union{} ") && return false
        dispatch_only = startswith(finding.reason, "internal instability / runtime dispatch (") &&
            !occursin("unoptimized frame", finding.reason)
        return !(dispatch_only && isempty(unexempted_dispatch(mi.specTypes, PACKAGE, EXEMPTIONS)))
    end
end

@testset "every compiled specialization is typestable" begin
    @info "typestable checks $(length(SPECIALIZATIONS)) specialization(s)"
    @test !isempty(SPECIALIZATIONS)
    failures = mapreduce(typestable_failures, vcat, SPECIALIZATIONS)
    isempty(failures) ||
        @info join(("$(f.func)$(f.signature) at $(f.file):$(f.line): $(f.reason)" for f in failures), "\n")
    @test isempty(failures)
end

# The allocation-free kernel files proved for `(:noalloc, :noboxing, :trim_compatible)`.
# `tracking/endgame_tracker/types.jl` holds only constructors and `show` methods, so it
# has no runtime kernels to sweep.
const STATIC_CORE = Set(
    [
        "core/abstract_types.jl",
        "core/linear_parameter_homotopy.jl",
        "core/symbolic_homotopy.jl",
        "core/system_evaluate.jl",
        "core/toric_homotopy.jl",
        "model_kit/interpreter.jl",
        "model_kit/taylor.jl",
        "primitives/double_f64.jl",
        "primitives/linear_algebra.jl",
        "primitives/norms.jl",
        "tracking/endgame_tracker/classification.jl",
        "tracking/endgame_tracker/lifecycle.jl",
        "tracking/endgame_tracker/numerics.jl",
        "tracking/endgame_tracker/singular.jl",
        "tracking/endgame_tracker/tracking.jl",
        "tracking/newton_corrector.jl",
        "tracking/predictor.jl",
        "tracking/tracker.jl",
        "tracking/valuation.jl",
    ]
)

function in_static_core(f)
    files = String[]
    for m in methods(f)
        m.module in PACKAGE || continue
        file = String(m.file)
        i = findlast("/src/", file)
        i === nothing || push!(files, file[(last(i) + 1):end])
    end
    return !isempty(files) && all(in(STATIC_CORE), files)
end

function static_core_exemptions(mod)
    exempt = Symbol[]
    haskey(NOT_KERNELS, mod) && append!(exempt, keys(NOT_KERNELS[mod]))
    haskey(EVALUATOR_BOUNDARY_KERNELS, mod) &&
        append!(exempt, keys(EVALUATOR_BOUNDARY_KERNELS[mod]))
    return exempt
end

# Pure methods of functions (`init!`, `update!`) whose other methods live in
# `NOT_KERNELS` or `EVALUATOR_BOUNDARY_KERNELS` are proved directly so they never
# lose coverage.
const MIXED_STATIC_SIGNATURES = [
    (HC.init!, (HC.WeightedNorm, HC.FSVec{ComplexF64})),
    (HC.init!, (HC.Jacobian,)),
    (HC.init!, (HC.Valuation,)),
    (HC.update!, (HC.WeightedNorm, HC.FSVec{ComplexF64})),
    (HC.update!, (HC.Valuation, HC.Predictor, Float64)),
]

# Outside the log call: an exception raised while a log record is built is caught
# by the logger and would not fail the gate.
const STATIC_CORE_PROOFS = vcat(
    mapreduce(vcat, PACKAGE) do mod
        StrictModeTest.test_compiled(
            mod;
            guarantees = (:noalloc, :noboxing, :trim_compatible),
            only = in_static_core,
            exempt = static_core_exemptions(mod),
        )
    end,
    StrictModeTest.test_signatures(
        MIXED_STATIC_SIGNATURES;
        guarantees = (:noalloc, :noboxing, :trim_compatible),
    ),
)
@info "STATIC_CORE proved $(length(STATIC_CORE_PROOFS)) signature(s)"
