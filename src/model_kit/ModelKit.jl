"""
    HomotopyContinuation.ModelKit

The symbolic layer: [`Expression`](@ref)s and [`@var`](@ref) variables, their
canonical form and calculus, and their lowering to an [`InstructionSequence`](@ref)
that an [`Interpreter`](@ref) or generated code evaluates, with Taylor arithmetic
for the path predictors. It owns the lowering of a straight-line program to the
interpreted or compiled kernels of an `Evaluator`. It builds on the numeric
primitives only and knows nothing of homotopies, tracking or solving. Its
user-facing names are re-exported by `HomotopyContinuation`.
"""
module ModelKit

using LinearAlgebra: LinearAlgebra
using Random: Random
using Serialization: Serialization
using EnumX: @enumx
using Moshi.Data: @data, isa_variant
using Moshi.Derive: @derive
using Moshi.Match: @match
using MultivariatePolynomials: MultivariatePolynomials
import MultivariatePolynomials: coefficients, degree, differentiate, monomials
import FunctionWrappers: FunctionWrapper
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, @RuntimeGeneratedFunction
using SciMLPublic: @public

using ..HomotopyContinuation: FSVec, FSMat, ComplexDF64, stable_sort!, stable_sort_by!,
    isgreater_than

RuntimeGeneratedFunctions.init(@__MODULE__)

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
include("lowering.jl")

# The user-facing symbolic interface.
export @var, @unique_var, Expression, variables, evaluate, subs, to_number
export expand, num_den, horner, to_dict, is_polynomial
export exponents_coefficients, poly_from_exponents_coefficients
export dense_poly, rand_poly, coeffs_as_dense_poly
export TaylorVector, InstructionSequence, Interpreter, execute!, CompileMode

# What the layers above build on.
export is_variable, variable, variable_array
export unique_variable, map_subscripts, as_variables, as_expressions
export divide_coefficients, expression_scale, has_real_coefficients
export expression_degrees, weighted_degrees, variable_group_degrees, default_variables
export support_coefficients
export rational_variables, effective_variables_excluding
export vectors, taylor_op_pow_int
export SystemSpec, EvaluatorKernels, Evaluator, lower, EMPTY_PARAMS
export evaluate!, evaluate_and_jacobian!, taylor!, nparameters
export evaluate_once!, evaluate_and_jacobian_once!
export compile_mode, instruction_sequences

# The tape vocabulary, for interpreters over other number types.
@public OpType, op_call, ExecInstruction, ExecInstructionT
@public generate_execute_arms, compile_exec_instructions

end # module
