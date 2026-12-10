# `EvaluatorKernels` are immutable and shared by every worker; each `SystemEvaluator`
# built from them owns its tapes.

struct SystemSpec
    eval_sequence::InstructionSequence
    jacobian_sequence::InstructionSequence
    size::Tuple{Int, Int}
    nparameters::Int
end

const TaylorKernels = Tuple{
    SysTaylor1FW, SysTaylor2FW, SysTaylor3FW,
    SysTaylor1ParamFW, SysTaylor2ParamFW, SysTaylor3ParamFW,
}

struct EvaluatorKernels
    spec::SystemSpec
    mode::CompileMode.T
    eval_instructions::Vector{ExecInstructionT}
    jacobian_instructions::Vector{ExecInstructionT}
    evaluate::SysEvalFW
    jacobian::SysEvalJacFW
    taylor::TaylorKernels
end

@noinline function uncompiled_kernel!(::Vararg{Any})::Nothing
    throw(ArgumentError("this kernel is interpreted and has no compiled form"))
end

function lower(spec::SystemSpec, mode::CompileMode.T)::EvaluatorKernels
    evaluate, jacobian = mode == CompileMode.INTERPRETED ?
        (SysEvalFW(uncompiled_kernel!), SysEvalJacFW(uncompiled_kernel!)) :
        compiled_evaluation_kernels(spec.eval_sequence, spec.jacobian_sequence)
    taylor = mode == CompileMode.COMPILED_ALL ?
        compiled_taylor_kernels(spec.eval_sequence) : uncompiled_taylor_kernels()
    return EvaluatorKernels(
        spec, mode,
        compile_exec_instructions(spec.eval_sequence.instructions),
        compile_exec_instructions(spec.jacobian_sequence.instructions),
        evaluate, jacobian, taylor,
    )
end

# A generated kernel captures no tape, so `lower` builds it once and every
# evaluator of the system shares it.
function compiled_taylor_kernels(seq_eval::InstructionSequence)
    _f1 = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_expr(seq_eval, Val(1)))
    _f2 = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_expr(seq_eval, Val(2)))
    _f3 = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_expr(seq_eval, Val(3)))
    _f1p = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_param_expr(seq_eval, Val(1)))
    _f2p = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_param_expr(seq_eval, Val(2)))
    _f3p = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_param_expr(seq_eval, Val(3)))
    return (
        SysTaylor1FW((u, tx, p) -> (_f1(u, tx, p); nothing)),
        SysTaylor2FW((u, tx, p) -> (_f2(u, tx, p); nothing)),
        SysTaylor3FW((u, tx, p) -> (_f3(u, tx, p); nothing)),
        SysTaylor1ParamFW((u, tx, tp) -> (_f1p(u, tx, tp); nothing)),
        SysTaylor2ParamFW((u, tx, tp) -> (_f2p(u, tx, tp); nothing)),
        SysTaylor3ParamFW((u, tx, tp) -> (_f3p(u, tx, tp); nothing)),
    )
end

function compiled_evaluation_kernels(
        seq_eval::InstructionSequence, seq_jac::InstructionSequence,
    )
    eval_fn = @RuntimeGeneratedFunction(instruction_sequence_to_eval_expr(seq_eval))
    jac_fn = @RuntimeGeneratedFunction(instruction_sequence_to_jac_expr(seq_jac))
    return (
        SysEvalFW((u, x, p) -> (eval_fn(u, x, p); nothing)),
        SysEvalJacFW((u, U, x, p) -> (jac_fn(u, U, x, p); nothing)),
    )
end

uncompiled_taylor_kernels()::TaylorKernels = (
    SysTaylor1FW(uncompiled_kernel!), SysTaylor2FW(uncompiled_kernel!),
    SysTaylor3FW(uncompiled_kernel!), SysTaylor1ParamFW(uncompiled_kernel!),
    SysTaylor2ParamFW(uncompiled_kernel!), SysTaylor3ParamFW(uncompiled_kernel!),
)

function (kernels::EvaluatorKernels)()::SystemEvaluator
    spec = kernels.spec
    interp_df64 = Interpreter(
        Vector{ComplexDF64}, spec.eval_sequence, kernels.eval_instructions,
    )
    evaluate, jacobian = kernels.mode == CompileMode.INTERPRETED ?
        interpreted_evaluation_kernels(kernels) : (kernels.evaluate, kernels.jacobian)
    taylor = kernels.mode == CompileMode.COMPILED_ALL ?
        kernels.taylor : interpreted_taylor_kernels(kernels)
    return SystemEvaluator(
        evaluate, interpreted_df64_fws(interp_df64)..., jacobian, taylor...,
        spec.size, spec.nparameters, SystemFactory(kernels),
    )
end

@noinline function execute_eval_fw!(
        u::AbstractVector, interp::Interpreter, x::AbstractVector, p::AbstractVector,
    )::Nothing
    if isempty(interp.sequence.parameters_range)
        load_inputs!(interp, x)
    else
        load_inputs!(interp, x, p)
    end
    execute_eval!(u, interp)
    return nothing
end

@noinline function execute_jac_fw!(
        u::AbstractVector, U::AbstractMatrix, interp::Interpreter,
        x::AbstractVector, p::AbstractVector,
    )::Nothing
    if isempty(interp.sequence.parameters_range)
        load_inputs!(interp, x)
    else
        load_inputs!(interp, x, p)
    end
    execute_jac!(u, U, interp)
    return nothing
end

function evaluate_once!(
        u::FSVec{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    if kernels.mode == CompileMode.INTERPRETED
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.eval_sequence, kernels.eval_instructions,
        )
        execute_eval_fw!(u, interp, x, p)
    else
        kernels.evaluate(u, x, p)
    end
    return nothing
end

function evaluate_and_jacobian_once!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    if kernels.mode == CompileMode.INTERPRETED
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.jacobian_sequence,
            kernels.jacobian_instructions,
        )
        execute_jac_fw!(u, U, interp, x, p)
    else
        kernels.jacobian(u, U, x, p)
    end
    return nothing
end

function interpreted_df64_fws(interp_df64::Interpreter{Vector{ComplexDF64}})
    return (
        SysEvalDF64FW((u, x, p) -> (execute_eval_fw!(u, interp_df64, x, p); nothing)),
        SysEvalDF64OutFW((u, x, p) -> (execute_eval_fw!(u, interp_df64, x, p); nothing)),
    )
end

function interpreted_evaluation_kernels(
        kernels::EvaluatorKernels,
    )::Tuple{SysEvalFW, SysEvalJacFW}
    spec = kernels.spec
    interp_f64 = Interpreter(
        Vector{ComplexF64}, spec.eval_sequence, kernels.eval_instructions,
    )
    interp_jac = Interpreter(
        Vector{ComplexF64}, spec.jacobian_sequence, kernels.jacobian_instructions,
    )
    return (
        SysEvalFW((u, x, p) -> (execute_eval_fw!(u, interp_f64, x, p); nothing)),
        SysEvalJacFW(
            (u, U, x, p) -> (execute_jac_fw!(u, U, interp_jac, x, p); nothing),
        ),
    )
end

function interpreted_taylor_kernels(kernels::EvaluatorKernels)::TaylorKernels
    seq = kernels.spec.eval_sequence
    instructions = kernels.eval_instructions
    interp_t1 = Interpreter(Vector{TruncatedTaylorSeries{2, ComplexF64}}, seq, instructions)
    interp_t2 = Interpreter(Vector{TruncatedTaylorSeries{3, ComplexF64}}, seq, instructions)
    interp_t3 = Interpreter(Vector{TruncatedTaylorSeries{4, ComplexF64}}, seq, instructions)
    taylor_1 = SysTaylor1FW(
        (u, tx, p) -> (execute_taylor!(u, Val(1), interp_t1, tx, p); nothing),
    )
    taylor_2 = SysTaylor2FW(
        (u, tx, p) -> (execute_taylor!(u, Val(2), interp_t2, tx, p); nothing),
    )
    taylor_3 = SysTaylor3FW(
        (u, tx, p) -> (execute_taylor!(u, Val(3), interp_t3, tx, p); nothing),
    )
    param_taylor = iszero(kernels.spec.nparameters) ?
        build_zero_parameter_taylor_fws(taylor_1, taylor_2, taylor_3) :
        build_parameter_taylor_fws(interp_t1, interp_t2, interp_t3)
    return (taylor_1, taylor_2, taylor_3, param_taylor...)
end

function build_zero_parameter_taylor_fws(
        taylor_1::SysTaylor1FW, taylor_2::SysTaylor2FW, taylor_3::SysTaylor3FW,
    )
    return (
        SysTaylor1ParamFW((u, tx, ::TaylorVector{2, ComplexF64}) -> (taylor_1(u, tx, EMPTY_PARAMS); nothing)),
        SysTaylor2ParamFW((u, tx, ::TaylorVector{3, ComplexF64}) -> (taylor_2(u, tx, EMPTY_PARAMS); nothing)),
        SysTaylor3ParamFW((u, tx, ::TaylorVector{4, ComplexF64}) -> (taylor_3(u, tx, EMPTY_PARAMS); nothing)),
    )
end

function build_parameter_taylor_fws(
        interp_t1::Interpreter{Vector{TruncatedTaylorSeries{2, ComplexF64}}},
        interp_t2::Interpreter{Vector{TruncatedTaylorSeries{3, ComplexF64}}},
        interp_t3::Interpreter{Vector{TruncatedTaylorSeries{4, ComplexF64}}},
    )
    return (
        SysTaylor1ParamFW((u, tx, tp) -> (execute_taylor!(u, Val(1), interp_t1, tx, tp); nothing)),
        SysTaylor2ParamFW((u, tx, tp) -> (execute_taylor!(u, Val(2), interp_t2, tx, tp); nothing)),
        SysTaylor3ParamFW((u, tx, tp) -> (execute_taylor!(u, Val(3), interp_t3, tx, tp); nothing)),
    )
end
