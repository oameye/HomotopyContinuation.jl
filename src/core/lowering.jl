# `EvaluatorKernels` are immutable and shared by every worker; each `SystemEvaluator`
# built from them owns its tapes.

# A generated evaluation kernel returns whether every divisor stayed in the window
# of `windowed_op_inv`; when one did not, the interpreter recomputes the outputs.
const SysEvalFW = FunctionWrapper{
    Bool, Tuple{
        FSVec{ComplexF64}, FSVec{ComplexF64}, FSVec{ComplexF64},
    },
}
const SysEvalJacFW = FunctionWrapper{
    Bool, Tuple{
        FSVec{ComplexF64}, FSMat{ComplexF64},
        FSVec{ComplexF64}, FSVec{ComplexF64},
    },
}
const SysTaylor1FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{2, ComplexF64}, FSVec{ComplexF64},
    },
}
const SysTaylor2FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{3, ComplexF64}, FSVec{ComplexF64},
    },
}
const SysTaylor3FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{4, ComplexF64}, FSVec{ComplexF64},
    },
}
const SysTaylor1ParamFW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{2, ComplexF64}, TaylorVector{2, ComplexF64},
    },
}
const SysTaylor2ParamFW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{3, ComplexF64}, TaylorVector{3, ComplexF64},
    },
}
const SysTaylor3ParamFW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{4, ComplexF64}, TaylorVector{4, ComplexF64},
    },
}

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
    return (SysEvalFW(eval_fn), SysEvalJacFW(jac_fn))
end

uncompiled_taylor_kernels()::TaylorKernels = (
    SysTaylor1FW(uncompiled_kernel!), SysTaylor2FW(uncompiled_kernel!),
    SysTaylor3FW(uncompiled_kernel!), SysTaylor1ParamFW(uncompiled_kernel!),
    SysTaylor2ParamFW(uncompiled_kernel!), SysTaylor3ParamFW(uncompiled_kernel!),
)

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
    elseif !kernels.evaluate(u, x, p)
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.eval_sequence, kernels.eval_instructions,
        )
        execute_eval_fw!(u, interp, x, p)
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
    elseif !kernels.jacobian(u, U, x, p)
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.jacobian_sequence,
            kernels.jacobian_instructions,
        )
        execute_jac_fw!(u, U, interp, x, p)
    end
    return nothing
end

struct InterpretedSystem <: AbstractSystem
    kernels::EvaluatorKernels
    interp_f64::Interpreter{Vector{ComplexF64}}
    interp_df64::Interpreter{Vector{ComplexDF64}}
    interp_jac::Interpreter{Vector{ComplexF64}}
    interp_t1::Interpreter{Vector{TruncatedTaylorSeries{2, ComplexF64}}}
    interp_t2::Interpreter{Vector{TruncatedTaylorSeries{3, ComplexF64}}}
    interp_t3::Interpreter{Vector{TruncatedTaylorSeries{4, ComplexF64}}}
    has_params::Bool
end

function InterpretedSystem(kernels::EvaluatorKernels)::InterpretedSystem
    spec = kernels.spec
    seq = spec.eval_sequence
    instrs = kernels.eval_instructions
    return InterpretedSystem(
        kernels,
        Interpreter(Vector{ComplexF64}, seq, instrs),
        Interpreter(Vector{ComplexDF64}, seq, instrs),
        Interpreter(Vector{ComplexF64}, spec.jacobian_sequence, kernels.jacobian_instructions),
        Interpreter(Vector{TruncatedTaylorSeries{2, ComplexF64}}, seq, instrs),
        Interpreter(Vector{TruncatedTaylorSeries{3, ComplexF64}}, seq, instrs),
        Interpreter(Vector{TruncatedTaylorSeries{4, ComplexF64}}, seq, instrs),
        !iszero(spec.nparameters),
    )
end

Base.size(S::InterpretedSystem)::Tuple{Int, Int} = S.kernels.spec.size
nparameters(S::InterpretedSystem)::Int = S.kernels.spec.nparameters
clone_system(S::InterpretedSystem)::InterpretedSystem = InterpretedSystem(S.kernels)

function evaluate!(
        u::FSVec{ComplexF64}, S::InterpretedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    execute_eval_fw!(u, S.interp_f64, x, p)
    return nothing
end

function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, S::InterpretedSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    execute_eval_fw!(u, S.interp_df64, x, p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::InterpretedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    execute_jac_fw!(u, U, S.interp_jac, x, p)
    return nothing
end

for (K, N, field) in ((1, 2, :interp_t1), (2, 3, :interp_t2), (3, 4, :interp_t3))
    @eval begin
        function taylor!(
                u::FSVec{ComplexF64}, ::Val{$K}, S::InterpretedSystem,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            execute_taylor!(u, Val($K), S.$field, tx, p)
            return nothing
        end

        function taylor!(
                u::FSVec{ComplexF64}, ::Val{$K}, S::InterpretedSystem,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            if S.has_params
                execute_taylor!(u, Val($K), S.$field, tx, tp)
            else
                execute_taylor!(u, Val($K), S.$field, tx, EMPTY_PARAMS)
            end
            return nothing
        end
    end
end

struct CompiledEvalSystem <: AbstractSystem
    kernels::EvaluatorKernels
    interp_f64::Interpreter{Vector{ComplexF64}}
    interp_jac::Interpreter{Vector{ComplexF64}}
    interp_df64::Interpreter{Vector{ComplexDF64}}
    interp_t1::Interpreter{Vector{TruncatedTaylorSeries{2, ComplexF64}}}
    interp_t2::Interpreter{Vector{TruncatedTaylorSeries{3, ComplexF64}}}
    interp_t3::Interpreter{Vector{TruncatedTaylorSeries{4, ComplexF64}}}
    has_params::Bool
end

function CompiledEvalSystem(kernels::EvaluatorKernels)::CompiledEvalSystem
    spec = kernels.spec
    seq = spec.eval_sequence
    instrs = kernels.eval_instructions
    return CompiledEvalSystem(
        kernels,
        Interpreter(Vector{ComplexF64}, seq, instrs),
        Interpreter(Vector{ComplexF64}, spec.jacobian_sequence, kernels.jacobian_instructions),
        Interpreter(Vector{ComplexDF64}, seq, instrs),
        Interpreter(Vector{TruncatedTaylorSeries{2, ComplexF64}}, seq, instrs),
        Interpreter(Vector{TruncatedTaylorSeries{3, ComplexF64}}, seq, instrs),
        Interpreter(Vector{TruncatedTaylorSeries{4, ComplexF64}}, seq, instrs),
        !iszero(spec.nparameters),
    )
end

Base.size(S::CompiledEvalSystem)::Tuple{Int, Int} = S.kernels.spec.size
nparameters(S::CompiledEvalSystem)::Int = S.kernels.spec.nparameters
clone_system(S::CompiledEvalSystem)::CompiledEvalSystem = CompiledEvalSystem(S.kernels)

@noinline function eval_compiled!(
        u::FSVec{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Bool
    return kernels.evaluate(u, x, p)
end

@noinline function eval_jac_compiled!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Bool
    return kernels.jacobian(u, U, x, p)
end

function evaluate!(
        u::FSVec{ComplexF64}, S::CompiledEvalSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    eval_compiled!(u, S.kernels, x, p) || execute_eval_fw!(u, S.interp_f64, x, p)
    return nothing
end

function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, S::CompiledEvalSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    execute_eval_fw!(u, S.interp_df64, x, p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::CompiledEvalSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    eval_jac_compiled!(u, U, S.kernels, x, p) ||
        execute_jac_fw!(u, U, S.interp_jac, x, p)
    return nothing
end

for (K, N, field) in ((1, 2, :interp_t1), (2, 3, :interp_t2), (3, 4, :interp_t3))
    @eval begin
        function taylor!(
                u::FSVec{ComplexF64}, ::Val{$K}, S::CompiledEvalSystem,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            execute_taylor!(u, Val($K), S.$field, tx, p)
            return nothing
        end

        function taylor!(
                u::FSVec{ComplexF64}, ::Val{$K}, S::CompiledEvalSystem,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            if S.has_params
                execute_taylor!(u, Val($K), S.$field, tx, tp)
            else
                execute_taylor!(u, Val($K), S.$field, tx, EMPTY_PARAMS)
            end
            return nothing
        end
    end
end

struct CompiledAllSystem <: AbstractSystem
    kernels::EvaluatorKernels
    interp_f64::Interpreter{Vector{ComplexF64}}
    interp_jac::Interpreter{Vector{ComplexF64}}
    interp_df64::Interpreter{Vector{ComplexDF64}}
end

function CompiledAllSystem(kernels::EvaluatorKernels)::CompiledAllSystem
    spec = kernels.spec
    return CompiledAllSystem(
        kernels,
        Interpreter(Vector{ComplexF64}, spec.eval_sequence, kernels.eval_instructions),
        Interpreter(Vector{ComplexF64}, spec.jacobian_sequence, kernels.jacobian_instructions),
        Interpreter(Vector{ComplexDF64}, spec.eval_sequence, kernels.eval_instructions),
    )
end

Base.size(S::CompiledAllSystem)::Tuple{Int, Int} = S.kernels.spec.size
nparameters(S::CompiledAllSystem)::Int = S.kernels.spec.nparameters
clone_system(S::CompiledAllSystem)::CompiledAllSystem = CompiledAllSystem(S.kernels)

function evaluate!(
        u::FSVec{ComplexF64}, S::CompiledAllSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    eval_compiled!(u, S.kernels, x, p) || execute_eval_fw!(u, S.interp_f64, x, p)
    return nothing
end

function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, S::CompiledAllSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    execute_eval_fw!(u, S.interp_df64, x, p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::CompiledAllSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    eval_jac_compiled!(u, U, S.kernels, x, p) ||
        execute_jac_fw!(u, U, S.interp_jac, x, p)
    return nothing
end

for (K, N, idx, pidx) in ((1, 2, 1, 4), (2, 3, 2, 5), (3, 4, 3, 6))
    @eval begin
        @noinline function taylor_compiled!(
                u::FSVec{ComplexF64}, ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            kernels.taylor[$idx](u, tx, p)
            return nothing
        end

        @noinline function taylor_compiled!(
                u::FSVec{ComplexF64}, ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            kernels.taylor[$pidx](u, tx, tp)
            return nothing
        end

        function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::CompiledAllSystem,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            taylor_compiled!(u, v, S.kernels, tx, p)
            return nothing
        end

        function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::CompiledAllSystem,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            taylor_compiled!(u, v, S.kernels, tx, tp)
            return nothing
        end
    end
end
