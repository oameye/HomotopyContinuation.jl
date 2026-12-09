function op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), op_call(op))
end

# A negative integer power inverts, a positive one does not.
function divides(instr::Instruction)::Bool
    op = instruction_op(instr)
    op == OpType.OP_POW_INT && return instruction_input(instr)[2] < 0
    return op == OpType.OP_INV || op == OpType.OP_INVSQR || op == OpType.OP_DIV
end

function windowed_op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), Symbol(:windowed_, op_call(op)))
end

function taylor_op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), Symbol(:taylor_, op_call(op)))
end

function build_tape_symbol_map(seq::InstructionSequence)::Dict{Int32, Any}
    tape_sym = Dict{Int32, Any}()
    for (i, k) in enumerate(seq.constants_range)
        tape_sym[Int32(k)] = seq.constants[i]
    end
    for (i, k) in enumerate(seq.variables_range)
        tape_sym[Int32(k)] = :(x[$i])
    end
    for (i, k) in enumerate(seq.parameters_range)
        tape_sym[Int32(k)] = :(p[$i])
    end
    return tape_sym
end

function taylor_preamble!(
        tape_sym::Dict{Int32, Any},
        preamble::Vector{Any},
        seq::InstructionSequence,
        N::Int,
    )::Nothing
    for (i, k) in enumerate(seq.constants_range)
        c = seq.constants[i]
        sym = Symbol(:_c, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = TruncatedTaylorSeries{$N, ComplexF64}($c)))
    end
    for (i, k) in enumerate(seq.variables_range)
        sym = Symbol(:_x, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = tx[$i]))
    end
    return nothing
end

function build_taylor_tape_symbol_map(
        seq::InstructionSequence, ::Val{K},
    )::Tuple{Dict{Int32, Any}, Vector{Any}} where {K}
    N = K + 1
    tape_sym = Dict{Int32, Any}()
    preamble = Any[]
    taylor_preamble!(tape_sym, preamble, seq, N)
    for (i, k) in enumerate(seq.parameters_range)
        sym = Symbol(:_p, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = TruncatedTaylorSeries{$N, ComplexF64}(p[$i])))
    end
    return tape_sym, preamble
end

function build_taylor_param_tape_symbol_map(
        seq::InstructionSequence, ::Val{K},
    )::Tuple{Dict{Int32, Any}, Vector{Any}} where {K}
    N = K + 1
    tape_sym = Dict{Int32, Any}()
    preamble = Any[]
    taylor_preamble!(tape_sym, preamble, seq, N)
    for (i, k) in enumerate(seq.parameters_range)
        sym = Symbol(:_p, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = tp[$i]))
    end
    return tape_sym, preamble
end

function emit_instruction_body!(
        body::Vector{Any},
        tape_sym::Dict{Int32, Any},
        instructions::Vector{Instruction},
        globalref_fn::F = op_globalref;
        windowed::Bool = false,
    )::Nothing where {F}
    for instr in instructions
        op = instruction_op(instr)
        inp = instruction_input(instr)
        out = instruction_output(instr)
        op == OpType.OP_STOP && break

        sym = Symbol(:τ, out)
        tape_sym[out] = sym
        operands = Any[
            should_use_index_not_reference(op, k) ? Int(inp[k]) : tape_sym[inp[k]]
                for k in 1:arity(op)
        ]
        if windowed && divides(instr)
            push!(body, :(($sym, ok) = $(Expr(:call, windowed_op_globalref(op), operands..., :ok))))
        else
            push!(body, :($sym = $(Expr(:call, globalref_fn(op), operands...))))
        end
    end
    return nothing
end

function taylor_extract_output!(
        body::Vector{Any},
        tape_sym::Dict{Int32, Any},
        seq::InstructionSequence,
        K::Int,
    )::Nothing
    ref(k::Int32) = tape_sym[k]
    if !seq.all_u_assigned
        push!(body, :(fill!(u, zero(eltype(u)))))
    end
    for (i, k) in seq.u_assignments
        push!(body, :(u[$i] = $(ref(Int32(k)))[$K]))
    end
    push!(body, :(return nothing))
    return nothing
end

function instruction_sequence_to_taylor_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, preamble = build_taylor_tape_symbol_map(seq, Val(K))
    body = copy(preamble)
    emit_instruction_body!(body, tape_sym, seq.instructions, taylor_op_globalref)
    taylor_extract_output!(body, tape_sym, seq, K)

    return :(
        (u, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, preamble = build_taylor_param_tape_symbol_map(seq, Val(K))
    body = copy(preamble)
    emit_instruction_body!(body, tape_sym, seq.instructions, taylor_op_globalref)
    taylor_extract_output!(body, tape_sym, seq, K)

    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_eval_expr(seq::InstructionSequence)::Expr
    tape_sym = build_tape_symbol_map(seq)
    body = Any[:(ok = true)]
    emit_instruction_body!(body, tape_sym, seq.instructions; windowed = true)

    ref(k::Int32) = tape_sym[k]
    if !seq.all_u_assigned
        push!(body, :(fill!(u, zero(eltype(u)))))
    end
    for (i, k) in seq.u_assignments
        push!(body, :(u[$i] = $(ref(Int32(k)))))
    end
    push!(body, :(return ok))

    return :(
        (u, x, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_jac_expr(seq::InstructionSequence)::Expr
    tape_sym = build_tape_symbol_map(seq)
    body = Any[:(ok = true)]
    emit_instruction_body!(body, tape_sym, seq.instructions; windowed = true)

    ref(k::Int32) = tape_sym[k]

    if !seq.all_U_assigned
        push!(body, :(fill!(U, zero(eltype(U)))))
    end
    for (j, k) in seq.U_assignments
        row = ((j - 1) % seq.output_dim) + 1
        col = ((j - 1) ÷ seq.output_dim) + 1
        push!(body, :(U[$row, $col] = $(ref(Int32(k)))))
    end

    if !seq.all_u_assigned
        push!(body, :(fill!(u, zero(eltype(u)))))
    end
    for (i, k) in seq.u_assignments
        push!(body, :(u[$i] = $(ref(Int32(k)))))
    end
    push!(body, :(return ok))

    return :(
        (u, U, x, p) -> @inbounds begin
            $(body...)
        end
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
    eval_factory = if any(divides, seq_eval.instructions)
        SysEvalFactoryFW(
            interp -> SysEvalFW(
                (u, x, p) -> (eval_fn(u, x, p) || execute_eval_fw!(u, interp, x, p); nothing),
            ),
        )
    else
        shared_eval = SysEvalFW((u, x, p) -> (eval_fn(u, x, p); nothing))
        SysEvalFactoryFW(_ -> shared_eval)
    end
    jac_factory = if any(divides, seq_jac.instructions)
        SysEvalJacFactoryFW(
            interp -> SysEvalJacFW(
                (u, U, x, p) -> (
                    jac_fn(u, U, x, p) || execute_jac_fw!(u, U, interp, x, p); nothing
                ),
            ),
        )
    else
        shared_jac = SysEvalJacFW((u, U, x, p) -> (jac_fn(u, U, x, p); nothing))
        SysEvalJacFactoryFW(_ -> shared_jac)
    end
    return eval_factory, jac_factory
end
