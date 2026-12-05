module HomotopyContinuationCertification

# Solution certification (Krawczyk / interval arithmetic + Arb fallback) for
# HomotopyContinuation. This is a separate package so the heavy Arblib
# binary dependency stays out of the core package (which keeps core TTFX
# minimal). Load this package to certify:
#
#     using HomotopyContinuation, HomotopyContinuationCertification
#     certify(F, solutions)

using Printf: Printf
using Random: Random
using ProgressMeter: ProgressMeter
using LinearAlgebra: LinearAlgebra

import MultivariatePolynomials as MP

using Arblib: Arblib, AcbMatrix, AcbRefVector, AcbRefMatrix, Mag
using EnumX: @enumx
using IntervalTrees: IntervalTrees
using OhMyThreads: @tasks, @set, @local
using Moshi.Match: @match
using SciMLPublic: @public

# Certification uses the exported and `@public` interface of HomotopyContinuation.
using HomotopyContinuation:
    HomotopyContinuation,
    System, LinearSubspace, slice, nparameters, parameters, base_point,
    InstructionSequence, Interpreter, execute!, instruction_sequences,
    newton, NewtonCache, solution, accuracy, residual,
    Result, PathResult, MonodromyResult, AbstractSolutionResult,
    AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode,
    ResultIterator, selection, restrict, is_success, npaths,
    foreach_path, replay_ntasks,
    make_progress, make_progress_spinner, NoProgress, next_progress!,
    Serial, Threaded

# The arbitrary-precision interpreter mirrors the tape's operation vocabulary,
# which is not public.
using HomotopyContinuation:
    ExecInstruction, ExecInstructionT, OpType, op_call, generate_execute_arms,
    compile_exec_instructions

import HomotopyContinuation: is_real, solution, solutions, real_solutions, nsolutions,
    nreal, statistics, add!, ncertified

include("interval_arithmetic.jl")
include("interval_arblib.jl")
include("acb_interpreter.jl")
include("certification.jl")
include("certification_arb.jl")
include("iterator_certification.jl")
include("statistics.jl")
include("monodromy_certification.jl")

export certify, Certification, IteratorCertification,
    CertificationResult, IteratorCertificationResult, DistinctCertifiedSolutions,
    SolutionCertificate, ExtendedSolutionCertificate, CertificationStatistics,
    certificates, solution_candidate, interval, krawczyk_interval, index,
    is_certified, is_real, is_complex, is_positive, solution,
    solutions, real_solutions, nsolutions, nreal, statistics,
    ncandidates, ncertified, nuncertified, nduplicates,
    add!, add_solutions!, AddSolutionCode, write_certificates,
    nstart_solutions, ntracked, nleaves, max_leaf_size,
    oversized_leaves, unsplittable_leaves, nleaf_splits

@public CertificationCache, BSPPartition, bsp, show_straight_line_program

end # module
