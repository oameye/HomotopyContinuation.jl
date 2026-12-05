## Lowering: one route from a system's data to its evaluator.
#
# A `SystemSpec` is data. `lower` turns it once into `EvaluatorKernels`, the
# immutable products every worker shares: the exec instruction vectors and, in the
# compiled modes, the generated kernels. Calling the kernels builds a fresh
# `SystemEvaluator` whose tapes belong to the caller alone.

"""
    SystemSpec

The data that defines how a system is evaluated: the straight-line programs for
`F(x, p)` and for `F(x, p)` with its Jacobian, the size `(nequations, nvariables)`
and the number of parameters. Immutable and free of tapes, so it is shared freely.
"""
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

"""
    EvaluatorKernels

The products of [`lower`](@ref) that every worker shares: `eval_instructions` and
`jacobian_instructions` decode the two sequences of `spec` once, and `evaluate`,
`jacobian` and `taylor` hold the generated kernels of the compiled modes. They
capture no tape. A kernel that `mode` interprets instead holds `uncompiled_kernel!`
and is never installed. Calling the kernels returns a fresh `SystemEvaluator`.
"""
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

"""
    lower(spec::SystemSpec, mode::CompileMode.T) -> EvaluatorKernels

Build the shared evaluation products of `spec` once. `CompileMode.COMPILED`
generates the evaluation and Jacobian kernels and `CompileMode.COMPILED_ALL` also
the Taylor kernels; every other kernel is interpreted on worker-local tapes.
"""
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

## ── Interpreted kernels on fresh tapes ──────────────────────────────────────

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

# One evaluation on a system that holds no tapes: the compiled kernels need none,
# and the interpreted route builds only the tape this call reads, not the full
# evaluator a worker keeps.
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
