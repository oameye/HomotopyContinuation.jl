using Test
using HomotopyContinuationCertification

# The exported names, frozen: a change to this list is a change to the public API.
const EXPORTED = [
    "AddSolutionCode", "Certification", "CertificationResult", "CertificationStatistics",
    "DistinctCertifiedSolutions", "ExtendedSolutionCertificate",
    "HomotopyContinuationCertification", "IteratorCertification",
    "IteratorCertificationResult", "SolutionCertificate", "add_solution!", "add_solutions!",
    "certificates", "certify", "index", "interval", "is_certified", "is_complex",
    "is_positive", "is_real", "krawczyk_interval", "max_leaf_size", "ncandidates",
    "ncertified", "nduplicates", "nleaf_splits", "nleaves", "nreal", "nsolutions",
    "nstart_solutions", "ntracked", "nuncertified", "oversized_leaves", "real_solutions",
    "solution", "solution_candidate", "solutions", "statistics", "unsplittable_leaves",
    "write_certificates",
]

# Not exported, declared `@public`: the extension interface.
const PUBLIC = [
    "BSPPartition", "CertificationCache", "bsp", "show_straight_line_program",
]

# The docstring lookup of `Docs.hasdoc`, which Julia 1.10 lacks.
has_docstring(m::Module, name::Symbol) =
    any(mod -> haskey(Docs.meta(mod), Docs.Binding(m, name)), Docs.modules)

@testset "frozen export list" begin
    exported = string.(filter(n -> Base.isexported(HomotopyContinuationCertification, n), names(HomotopyContinuationCertification)))
    @test setdiff(exported, EXPORTED) == String[]
    @test setdiff(EXPORTED, exported) == String[]
end

# `@public` takes effect from Julia 1.11 on.
if isdefined(Base, :ispublic)
    @testset "frozen public list" begin
        public = string.(filter(n -> !Base.isexported(HomotopyContinuationCertification, n), names(HomotopyContinuationCertification)))
        @test setdiff(public, PUBLIC) == String[]
        @test setdiff(PUBLIC, public) == String[]
    end
end

@testset "every exported and public name has a docstring" begin
    undocumented = filter(n -> !has_docstring(HomotopyContinuationCertification, Symbol(n)), [EXPORTED; PUBLIC])
    @test undocumented == String[]
end
