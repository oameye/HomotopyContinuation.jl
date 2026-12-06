## Wire formats for the system types a builder carries.
#
# A `SystemEvaluator` is a bundle of `FunctionWrapper`s closing over interpreter
# tapes, whose gensym'd types the generic serializer would have to match across
# processes. The instruction sequences are plain data and are the source of truth,
# so each of these ships them and rebuilds the evaluator on the far side.

const AbstractSer = Serialization.AbstractSerializer

# ── SystemEvaluator ─────────────────────────────────────────────────────────
#
# The kernel wrappers cannot cross a process; the rebuild thunk can, so ship that
# and call it. This is how a homotopy reaches another process.
function Serialization.serialize(s::AbstractSer, ev::HCN.SystemEvaluator)
    Serialization.serialize_type(s, HCN.SystemEvaluator)
    Serialization.serialize(s, ev._clone[])
    return nothing
end

function Serialization.deserialize(
        s::AbstractSer, ::Type{HCN.SystemEvaluator},
    )::HCN.SystemEvaluator
    return Serialization.deserialize(s)()::HCN.SystemEvaluator
end

# Shared kernels hold generated code, so only the spec and the mode ship and the
# far side lowers them again.
function Serialization.serialize(s::AbstractSer, kernels::HCN.EvaluatorKernels)
    Serialization.serialize_type(s, HCN.EvaluatorKernels)
    Serialization.serialize(s, kernels.spec)
    Serialization.serialize(s, kernels.mode)
    return nothing
end

function Serialization.deserialize(
        s::AbstractSer, ::Type{HCN.EvaluatorKernels},
    )::HCN.EvaluatorKernels
    spec = Serialization.deserialize(s)::HCN.SystemSpec
    mode = Serialization.deserialize(s)::HCN.CompileMode.T
    return HCN.lower(spec, mode)
end

# ── System ──────────────────────────────────────────────────────────────────

function Serialization.serialize(s::AbstractSer, sys::HCN.System)
    Serialization.serialize_type(s, typeof(sys))
    Serialization.serialize(s, collect(sys.polys))
    Serialization.serialize(s, collect(sys.parameters))
    Serialization.serialize(s, collect(sys.variables))
    Serialization.serialize(s, sys.spec)
    Serialization.serialize(s, sys.degrees)
    Serialization.serialize(s, sys.equation_scales)
    Serialization.serialize(s, sys.variable_groups)
    Serialization.serialize(s, sys.group_degrees)
    Serialization.serialize(s, sys.is_homogeneous)
    Serialization.serialize(s, sys.compile_mode)
    return nothing
end

function Serialization.deserialize(s::AbstractSer, ::Type{HCN.System})::HCN.System
    polys = Serialization.deserialize(s)::Vector{HCN.Expression}
    parameters = Serialization.deserialize(s)::Vector{HCN.Expression}
    variables = Serialization.deserialize(s)::Vector{HCN.Expression}
    spec = Serialization.deserialize(s)::HCN.SystemSpec
    degrees = Serialization.deserialize(s)::Vector{Int}
    scales = Serialization.deserialize(s)::Vector{Float64}
    variable_groups = Serialization.deserialize(s)::Vector{Vector{Int}}
    group_degrees = Serialization.deserialize(s)::Matrix{Int}
    is_homogeneous = Serialization.deserialize(s)::Bool
    compile_mode = Serialization.deserialize(s)::HCN.CompileMode.T
    return HCN.build_system(
        compile_mode, polys, parameters, variables, spec, degrees, scales,
        variable_groups, group_degrees, is_homogeneous,
    )
end

# ── SupportSystem ──────────────────────────────────────────────────────────

function Serialization.serialize(s::AbstractSer, sys::HCN.SupportSystem)
    Serialization.serialize_type(s, typeof(sys))
    Serialization.serialize(s, sys.spec)
    return nothing
end

function Serialization.deserialize(
        s::AbstractSer, ::Type{HCN.SupportSystem},
    )::HCN.SupportSystem
    return HCN.SupportSystem(Serialization.deserialize(s)::HCN.SystemSpec)
end

# ── FixedParameterSystem ────────────────────────────────────────────────────

# Only the source and the values ship; the binding is rebuilt on the far side.
function Serialization.serialize(s::AbstractSer, F::HCN.FixedParameterSystem)
    Serialization.serialize_type(s, typeof(F))
    Serialization.serialize(s, F.system)
    Serialization.serialize(s, F.parameters)
    return nothing
end

function Serialization.deserialize(
        s::AbstractSer, ::Type{HCN.FixedParameterSystem{S}},
    )::HCN.FixedParameterSystem{S} where {S}
    system = Serialization.deserialize(s)::S
    values = Serialization.deserialize(s)::Vector{ComplexF64}
    return HCN.FixedParameterSystem(system, values)
end

# ── CompositionSystem ───────────────────────────────────────────────────────

stage_system(stage::HCN.CompositionStage) =
    (stage.factory[]::HCN.SystemCloner).system

function Serialization.serialize(s::AbstractSer, C::HCN.CompositionSystem)
    Serialization.serialize_type(s, typeof(C))
    Serialization.serialize(s, [stage_system(stage) for stage in C.stages])
    Serialization.serialize(s, C.variables)
    Serialization.serialize(s, C.parameters)
    Serialization.serialize(s, C.degrees)
    Serialization.serialize(s, C.is_homogeneous)
    return nothing
end

function Serialization.deserialize(
        s::AbstractSer, ::Type{HCN.CompositionSystem},
    )::HCN.CompositionSystem
    stage_systems = Serialization.deserialize(s)::Vector
    variables = Serialization.deserialize(s)::Vector{HCN.Expression}
    parameters = Serialization.deserialize(s)::Vector{HCN.Expression}
    degrees = Serialization.deserialize(s)::Vector{Int}
    is_homogeneous = Serialization.deserialize(s)::Bool
    stages = HCN.CompositionStage[
        only(HCN.composition_stages(sys::HCN.System)) for sys in stage_systems
    ]
    return HCN.CompositionSystem(
        stages, HCN.fold_composition(stages), variables, parameters,
        degrees, is_homogeneous,
    )
end
