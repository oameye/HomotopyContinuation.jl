## Interpreter: tape-based execution engine for InstructionSequence

operand_fields(op::OpType.T)::Vector{Any} = Any[Symbol(:arg_, k) for k in 1:arity(op)]

exec_variant(op::OpType.T)::Expr = Expr(:., :ExecInstruction, QuoteNode(Symbol(op)))

@eval @data ExecInstruction begin
    $(
        map(instances(OpType.T)) do op
            fields = [:($f::Int32) for f in [operand_fields(op); :output]]
            Expr(:struct, false, Symbol(op), Expr(:block, fields...))
        end...
    )
end

const ExecInstructionT = typeof(ExecInstruction.OP_STOP(Int32(0)))

"""
    Interpreter(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector}

Run the straight-line program `seq` with [`execute!`](@ref) on a tape of type `V`,
so in the number type `eltype(V)`; the constants of `seq` are converted to it. The
tape is mutable state: an interpreter belongs to one task.
"""
struct Interpreter{V <: AbstractVector}
    sequence::InstructionSequence
    instructions::Vector{ExecInstructionT}
    tape::V
end

function Base.show(io::IO, I::Interpreter{V}) where {V}
    return print(io, "Interpreter{", V, "} for ", length(I.sequence), " instructions")
end

## Construction

"""
    create_tape(::Type{V}, seq::InstructionSequence) where {V<:AbstractVector}

Allocate a zero-initialized tape of the correct size and pre-load constants.
"""
function create_tape(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector}
    T = eltype(V)
    tape = V(undef, seq.tape_space_needed)
    @inbounds for j in eachindex(tape)
        tape[j] = zero(T)
    end
    @inbounds for (i, k) in enumerate(seq.constants_range)
        tape[k] = convert(T, seq.constants[i])
    end
    return tape
end

Interpreter(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector} =
    Interpreter(V, seq, compile_exec_instructions(seq.instructions))

# A fresh tape around instructions decoded once and shared between interpreters.
Interpreter(
    ::Type{V}, seq::InstructionSequence, instructions::Vector{ExecInstructionT},
) where {V <: AbstractVector} = Interpreter{V}(seq, instructions, create_tape(V, seq))

## Inner execution loop — variant-based dispatch

function compile_exec_instruction_branches()::Vector{Tuple{Expr, Expr}}
    return [
        (
            :(op == $op),
            :(return $(Expr(:call, exec_variant(op), operand_fields(op)..., :out))),
        ) for op in instances(OpType.T)
    ]
end

@eval @inline function compile_exec_instruction(instr::Instruction)::ExecInstructionT
    arg_1, arg_2, arg_3, arg_4 = instr.input
    out = instr.output
    op = instr.op
    $(
        nested_ifs(
            compile_exec_instruction_branches(),
            :(error("Unknown instruction op: ", op)),
        )
    )
end

function compile_exec_instructions(
        instructions::Vector{Instruction},
    )::Vector{ExecInstructionT}
    compiled = Vector{ExecInstructionT}(undef, length(instructions))
    @inbounds for i in eachindex(instructions)
        compiled[i] = compile_exec_instruction(instructions[i])
    end
    return compiled
end

## Generated single-function execute loops

function execute_operands(op::OpType.T)::Vector{Any}
    return Any[
        should_use_index_not_reference(op, k) ? field : :(tape[$field])
            for (k, field) in enumerate(operand_fields(op))
    ]
end

function generate_execute_arms(arm_body::Function)::Vector{Expr}
    return map(collect(instances(OpType.T))) do op
        pattern = Expr(:call, exec_variant(op), operand_fields(op)..., :output)
        body = op == OpType.OP_STOP ? :(return nothing) : arm_body(op, execute_operands(op))
        Expr(:call, :(=>), pattern, body)
    end
end

value_arm(fn_name::Symbol, operands::Vector{Any})::Expr =
    :(@inbounds tape[output] = $(Expr(:call, fn_name, operands...)))

let arms = generate_execute_arms((op, operands) -> value_arm(op_call(op), operands))
    @eval Base.@propagate_inbounds function execute_instructions!(
            tape::AbstractVector,
            instructions::Vector{ExecInstructionT},
        )::Nothing
        @inbounds for instr in instructions
            @match instr begin
                $(arms...)
            end
        end
        return nothing
    end
end

let arms = generate_execute_arms(
        (op, operands) -> value_arm(Symbol(:taylor_, op_call(op)), operands),
    )
    @eval @noinline function execute_taylor_instructions!(
            tape::AbstractVector,
            instructions::Vector{ExecInstructionT},
        )::Nothing
        @inbounds for instr in instructions
            @match instr begin
                $(arms...)
            end
        end
        return nothing
    end
end

## execute! helpers

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter, x::AbstractVector,
    )::Nothing
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        I.tape[k] = x[i]
    end
    return nothing
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter, x::AbstractVector, p::AbstractVector,
    )::Nothing
    @inbounds for (i, k) in enumerate(I.sequence.parameters_range)
        I.tape[k] = p[i]
    end
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        I.tape[k] = x[i]
    end
    return nothing
end

Base.@propagate_inbounds function extract_u!(u::AbstractVector, I::Interpreter)::Nothing
    I.sequence.all_u_assigned || fill!(u, zero(eltype(u)))
    @inbounds for (i, k) in I.sequence.u_assignments
        u[i] = I.tape[k]
    end
    return nothing
end

Base.@propagate_inbounds function extract_U!(U::AbstractMatrix, I::Interpreter)::Nothing
    I.sequence.all_U_assigned || fill!(U, zero(eltype(U)))
    idx = CartesianIndices((I.sequence.output_dim, size(U, 2)))
    @inbounds for (j, k) in I.sequence.U_assignments
        U[idx[j]] = I.tape[k]
    end
    return nothing
end

## execute! — evaluate system

Base.@propagate_inbounds function execute_eval!(u::AbstractVector, I::Interpreter)
    @inbounds execute_instructions!(I.tape, I.instructions)
    extract_u!(u, I)
    return u
end

Base.@propagate_inbounds function execute_jac!(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter,
    )
    @inbounds execute_instructions!(I.tape, I.instructions)
    extract_U!(U, I)
    extract_u!(u, I)
    return u
end

"""
    execute!(u, I::Interpreter, x, p)
    execute!(u, U, I::Interpreter, x, p)

Evaluate the program of `I` at the variables `x` and parameters `p` into `u`, and
with a program that computes a Jacobian also the Jacobian in `x` into `U`. A
parameter-free program takes an empty `p`, or `p` may be omitted.
"""
Base.@propagate_inbounds function execute!(
        u::AbstractVector, I::Interpreter, x::AbstractVector,
    )
    isempty(I.sequence.parameters_range) ||
        error("Interpreter expects parameters; call execute!(u, I, x, p)")
    load_inputs!(I, x)
    return execute_eval!(u, I)
end

Base.@propagate_inbounds function execute!(
        u::AbstractVector, I::Interpreter, x::AbstractVector, p::AbstractVector,
    )
    load_inputs!(I, x, p)
    return execute_eval!(u, I)
end

Base.@propagate_inbounds function execute!(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter, x::AbstractVector,
    )
    isempty(I.sequence.parameters_range) ||
        error("Interpreter expects parameters; call execute!(u, U, I, x, p)")
    load_inputs!(I, x)
    return execute_jac!(u, U, I)
end

Base.@propagate_inbounds function execute!(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter,
        x::AbstractVector, p::AbstractVector,
    )
    load_inputs!(I, x, p)
    return execute_jac!(u, U, I)
end

## execute_taylor! — evaluate Taylor coefficients

"""
    execute_taylor!(u, ::Val{K}, I, tx, p) where K

Execute the interpreter on Taylor series inputs to compute Taylor coefficients.

- `u::AbstractVector` — output vector (length = output_dim), receives order-K coefficients
- `Val{K}` — the Taylor order to extract
- `I::Interpreter` — the interpreter (tape element type must be `TruncatedTaylorSeries{N,T}`)
- `tx::TaylorVector` — Taylor coefficients of the variables
- `p::AbstractVector` — parameter values (scalars, not Taylor series)

The tape stores `TruncatedTaylorSeries` values throughout execution.
Constants and parameters are promoted to order-0 Taylor series automatically
via the tape's element type conversion.
"""
@noinline function execute_taylor!(
        u::AbstractVector,
        ::Val{K},
        I::Interpreter,
        tx::TaylorVector,
        p::AbstractVector,
    ) where {K}
    vars_range = I.sequence.variables_range
    params_range = I.sequence.parameters_range
    TapeEltype = eltype(I.tape)

    # Load parameters as order-0 Taylor series
    @inbounds for (i, k) in enumerate(params_range)
        I.tape[k] = convert(TapeEltype, p[i])
    end
    # Load variables as full Taylor series
    @inbounds for (i, k) in enumerate(vars_range)
        I.tape[k] = tx[i]
    end
    execute_taylor_instructions!(I.tape, I.instructions)

    # Extract order-K coefficients into u (skip the zero-fill when every
    # output index is assigned, mirroring extract_u!)
    I.sequence.all_u_assigned || fill!(u, zero(eltype(u)))
    @inbounds for (i, k) in I.sequence.u_assignments
        u[i] = I.tape[k][K]
    end

    return u
end
