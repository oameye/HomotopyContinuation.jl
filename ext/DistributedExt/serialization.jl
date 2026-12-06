# The instruction sequences are plain data and the source of truth, so these ship them
# and rebuild the evaluator on the far side instead of serializing gensym'd tapes.

const AbstractSer = Serialization.AbstractSerializer

# The kernel wrappers cannot cross a process; the rebuild thunk can.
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

function Serialization.serialize(s::AbstractSer, sys::HCN.System)
    Serialization.serialize_type(s, typeof(sys))
    Serialization.serialize(s, collect(sys.polys))
    Serialization.serialize(s, collect(sys.parameters))
    Serialization.serialize(s, collect(sys.variables))
    Serialization.serialize(s, sys.kernels)
    Serialization.serialize(s, sys.degrees)
    Serialization.serialize(s, sys.equation_scales)
    Serialization.serialize(s, sys.variable_groups)
    Serialization.serialize(s, sys.group_degrees)
    Serialization.serialize(s, sys.is_homogeneous)
    return nothing
end

function Serialization.deserialize(s::AbstractSer, ::Type{HCN.System})::HCN.System
    polys = Serialization.deserialize(s)::Vector{HCN.Expression}
    parameters = Serialization.deserialize(s)::Vector{HCN.Expression}
    variables = Serialization.deserialize(s)::Vector{HCN.Expression}
    kernels = Serialization.deserialize(s)::HCN.EvaluatorKernels
    degrees = Serialization.deserialize(s)::Vector{Int}
    scales = Serialization.deserialize(s)::Vector{Float64}
    variable_groups = Serialization.deserialize(s)::Vector{Vector{Int}}
    group_degrees = Serialization.deserialize(s)::Matrix{Int}
    is_homogeneous = Serialization.deserialize(s)::Bool
    return HCN.build_system(
        kernels, polys, parameters, variables, degrees, scales,
        variable_groups, group_degrees, is_homogeneous,
    )
end
