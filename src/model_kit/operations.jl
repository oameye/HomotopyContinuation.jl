## Code generation helpers

"""
    nested_ifs(cond_body, elsebranch)

Build a nested if-elseif-else expression from `[(condition, body), ...]` pairs.
Used at code-generation time to build dispatch chains.
"""
function nested_ifs(cond_body::Vector{Tuple{Expr, Expr}}, elsebranch::Expr)::Expr
    expr = elsebranch
    for i in length(cond_body):-1:1
        cond, body = cond_body[i]
        expr = Expr(i == 1 ? :if : :elseif, cond, body, expr)
    end
    return expr
end

# The instruction set of the expression tape, one row `(opcode, arity, immediate)` per
# operation; `immediate` is the input slot holding a literal integer instead of a tape
# index, or `0`. Opcode `OP_X` evaluates by the scalar rule `op_x`; an interpreter over
# another number type supplies `taylor_op_x` or `acb_op_x!`. `OpType`, the
# `ExecInstruction` variants and every generated dispatch switch follow the row order,
# and a switch tests its arms in that order, so the rare transcendental operations come
# after the arithmetic that dominates a polynomial tape.
const INSTRUCTION_SET = (
    (:OP_STOP, 0, 0),
    (:OP_CB, 1, 0), # a ^ 3
    (:OP_COS, 1, 0), # cos(a)
    (:OP_INV, 1, 0), # 1 / a
    (:OP_INVSQR, 1, 0), # 1 / a^2
    (:OP_NEG, 1, 0), # -a
    (:OP_SIN, 1, 0), # sin(a)
    (:OP_SQR, 1, 0), # a ^ 2
    (:OP_SQRT, 1, 0), # √(a)
    (:OP_IDENTITY, 1, 0), # a
    (:OP_ADD, 2, 0), # a + b
    (:OP_DIV, 2, 0), # a / b
    (:OP_MUL, 2, 0), # a * b
    (:OP_SUB, 2, 0), # a - b
    (:OP_POW_INT, 2, 2), # a ^ p where p isa Integer
    (:OP_ADD3, 3, 0), # a + b + c
    (:OP_MUL3, 3, 0), # a * b * c
    (:OP_MULADD, 3, 0), # a * b + c
    (:OP_MULSUB, 3, 0), # a * b - c
    (:OP_SUBMUL, 3, 0), # c - a * b
    (:OP_ADD4, 4, 0), # a + b + c + d
    (:OP_MUL4, 4, 0), # a * b * c * d
    (:OP_MULMULADD, 4, 0), # a * b + c * d
    (:OP_MULMULSUB, 4, 0), # a * b - c * d
    (:OP_ACOS, 1, 0), # cos⁻¹(a)
    (:OP_ASIN, 1, 0), # sin⁻¹(a)
    (:OP_COSH, 1, 0), # cosh(a)
    (:OP_EXP, 1, 0), # e^a
    (:OP_LOG, 1, 0), # log(a), principal branch
    (:OP_SINH, 1, 0), # sinh(a)
    (:OP_TAN, 1, 0), # tan(a)
    (:OP_TANH, 1, 0), # tanh(a)
    (:OP_POW, 2, 0), # a ^ b where b is a non-integer number, read from the tape
)

@eval @enumx OpType::Int8 begin
    $(map(first, INSTRUCTION_SET)...)
end

const OP_ARITY = map(row -> row[2], INSTRUCTION_SET)
const OP_IMMEDIATE_INPUT = map(row -> row[3], INSTRUCTION_SET)
const OP_CALL = map(row -> Symbol(lowercase(String(row[1]))), INSTRUCTION_SET)

@inline op_index(op::OpType.T) = Int(op) + 1

@inline arity(op::OpType.T)::Int = @inbounds OP_ARITY[op_index(op)]
@inline op_call(op::OpType.T)::Symbol = @inbounds OP_CALL[op_index(op)]

@inline function should_use_index_not_reference(op::OpType.T, index::Int)::Bool
    return @inbounds OP_IMMEDIATE_INPUT[op_index(op)] == index
end

# arity 0
@inline op_stop() = nothing

# arity 1

# Generic fallback: 2 complex multiplications (8 real muls)
@inline op_cb(x) = x * x * x
# Specialized for Complex: use op_sqr (2 real muls via Karatsuba) + 1 complex mul (4 real muls) = 6 real muls total
@inline function op_cb(z::Complex)
    x, y = reim(z)
    a = (x + y) * (x - y)  # real part of z²
    b = (x + x) * y         # imag part of z²
    return Complex(a * x - b * y, a * y + b * x)
end

@inline op_cos(x) = cos(x)
@inline op_identity(x) = identity(x)
@inline op_inv(x) = inv(x)
@inline op_inv(x::Complex) = Base.FastMath.inv_fast(x)

@inline op_invsqr(x) = op_sqr(op_inv(x))
@inline op_neg(x) = -x
@inline op_sin(x) = sin(x)

# Generic fallback
@inline op_sqr(x) = x * x
# Specialized for Complex: Karatsuba avoids one real mul (2 real muls instead of 4)
@inline function op_sqr(z::Complex)
    x, y = reim(z)
    return Complex((x + y) * (x - y), (x + x) * y)
end

@inline op_sqrt(x) = sqrt(x)

# arity 2
@inline op_add(a, b) = a + b
@inline op_div(a, b) = Base.FastMath.div_fast(a, b)
@inline op_mul(a, b) = a * b
@inline op_sub(a, b) = a - b

@inline op_pow_int(x, p::Integer) =
    p > 0 ? Base.power_by_squaring(x, p) : op_inv(Base.power_by_squaring(x, -p))

# arity 3
@inline op_add3(x, y, z) = x + y + z
@inline op_mul3(x, y, z) = x * y * z
# Generic: plain multiply-add
@inline op_muladd(x, y, z) = x * y + z
# For real floats, use muladd which maps to a hardware FMA instruction when available
@inline op_muladd(x::T, y::T, z::T) where {T <: AbstractFloat} = muladd(x, y, z)
@inline op_mulsub(x, y, z) = x * y - z
@inline op_submul(x, y, z) = z - x * y

# arity 4
@inline op_add4(a, b, c, d) = a + b + c + d
@inline op_mul4(a, b, c, d) = a * b * c * d
@inline op_mulmuladd(a, b, c, d) = a * b + c * d
@inline op_mulmulsub(a, b, c, d) = a * b - c * d

# transcendental
@inline op_acos(x) = acos(x)
@inline op_asin(x) = asin(x)
@inline op_cosh(x) = cosh(x)
@inline op_exp(x) = exp(x)
@inline op_log(x) = log(x)
@inline op_sinh(x) = sinh(x)
@inline op_tan(x) = tan(x)
@inline op_tanh(x) = tanh(x)
@inline op_pow(x, r) = x^r
