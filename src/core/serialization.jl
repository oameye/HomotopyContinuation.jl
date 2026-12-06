# The instruction sequences are plain data and the source of truth, so these ship them
# and rebuild the evaluator on the far side instead of serializing gensym'd tapes.

# The kernel wrappers cannot cross a process; the rebuild thunk can.
function Serialization.serialize(s::Serialization.AbstractSerializer, ev::SystemEvaluator)
    Serialization.serialize_type(s, SystemEvaluator)
    Serialization.serialize(s, ev._clone[])
    return nothing
end

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{SystemEvaluator},
    )::SystemEvaluator
    return Serialization.deserialize(s)()::SystemEvaluator
end

# Shared kernels hold generated code, so only the spec and the mode ship and the
# far side lowers them again.
function Serialization.serialize(
        s::Serialization.AbstractSerializer, kernels::EvaluatorKernels,
    )
    Serialization.serialize_type(s, EvaluatorKernels)
    Serialization.serialize(s, kernels.spec)
    Serialization.serialize(s, kernels.mode)
    return nothing
end

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{EvaluatorKernels},
    )::EvaluatorKernels
    spec = Serialization.deserialize(s)::SystemSpec
    mode = Serialization.deserialize(s)::CompileMode.T
    return lower(spec, mode)
end

function Serialization.serialize(s::Serialization.AbstractSerializer, sys::System)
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

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{System},
    )::System
    polys = Serialization.deserialize(s)::Vector{Expression}
    parameters = Serialization.deserialize(s)::Vector{Expression}
    variables = Serialization.deserialize(s)::Vector{Expression}
    kernels = Serialization.deserialize(s)::EvaluatorKernels
    degrees = Serialization.deserialize(s)::Vector{Int}
    scales = Serialization.deserialize(s)::Vector{Float64}
    variable_groups = Serialization.deserialize(s)::Vector{Vector{Int}}
    group_degrees = Serialization.deserialize(s)::Matrix{Int}
    is_homogeneous = Serialization.deserialize(s)::Bool
    return build_system(
        kernels, polys, parameters, variables, degrees, scales,
        variable_groups, group_degrees, is_homogeneous,
    )
end
