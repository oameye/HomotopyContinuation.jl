"""
    HomotopyContinuation.ModelKit

The symbolic layer: [`Expression`](@ref)s and [`@var`](@ref) variables, their
canonical form and calculus, and their lowering to an [`InstructionSequence`](@ref)
that an [`Interpreter`](@ref) or generated code evaluates, with Taylor arithmetic
for the path predictors. It builds on the numeric primitives only and knows nothing
of systems, homotopies, tracking or solving. Its user-facing names are re-exported
by `HomotopyContinuation`.
"""
module ModelKit

using LinearAlgebra: LinearAlgebra
using Random: Random
using EnumX: @enumx
using Moshi.Data: @data, isa_variant
using Moshi.Derive: @derive
using Moshi.Match: @match
using MultivariatePolynomials: MultivariatePolynomials
import MultivariatePolynomials: coefficients, degree, differentiate, monomials

using ..HomotopyContinuation: FSMat, stable_sort!, stable_sort_by!, isgreater_than

const MP = MultivariatePolynomials

include("taylor.jl")
include("operations.jl")
include("instruction_sequence.jl")

include("sexpr.jl")
include("expression.jl")
include("symbolic_utils.jl")
include("cse.jl")
include("tape_compiler.jl")

include("polynomial_compiler.jl")
include("expression_compiler.jl")
include("interpreter.jl")
include("codegen.jl")
include("polynomial_input.jl")

# The user-facing symbolic interface.
export @var, @unique_var, Expression, variables, evaluate, subs, to_number
export expand, num_den, horner, to_dict, is_polynomial
export exponents_coefficients, poly_from_exponents_coefficients
export dense_poly, rand_poly, coeffs_as_dense_poly
export TaylorVector, InstructionSequence, Interpreter, execute!

# What the layers above build on.
export SymExpr, is_variable, variable, variable_array, polynomial_variable
export unique_variable, map_subscripts
export eadd, emul, split_coefficient, expression_scale, has_real_coefficients
export expression_degrees, weighted_degrees, default_variables
export rational_variables, effective_variables_excluding
export TruncatedTaylorSeries, vectors, taylor_op_pow_int
export build_instruction_sequence_from_expressions
export TapeCompiler, MonomialCache, MonomialKey, initialize_placeholder_slots!
export get_constant_slot!, cached_monomial_slot!, coeff_mul_slot!
export compile_sum_products!, finalize_compiler
export ExecInstructionT, compile_exec_instructions, load_inputs!
export execute_eval!, execute_jac!, execute_taylor!
export instruction_sequence_to_eval_expr, instruction_sequence_to_jac_expr
export instruction_sequence_to_taylor_expr, instruction_sequence_to_taylor_param_expr

end # module
