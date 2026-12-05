## What the three certification outcomes share: the distinct certified solutions
## and the counts of `ncandidates` and its family.

const CertificationOutcome = Union{
    CertificationResult, IteratorCertificationResult, DistinctCertifiedSolutions,
}

# The two that hold certificates read their solutions off them.
const CertificateHolder = Union{CertificationResult, DistinctCertifiedSolutions}

"""
    solutions(R; only_real = false)

Return the midpoints of the certified intervals of the distinct certified
solutions of a [`CertificationResult`](@ref), an
[`IteratorCertificationResult`](@ref) or a [`DistinctCertifiedSolutions`](@ref),
or of the ones certified real with `only_real`.
"""
solutions(R::CertificateHolder; only_real::Bool = false)::Vector{Vector{ComplexF64}} =
    map(solution, certificates(R; only_real))

"""
    real_solutions(R)

Return the real parts of the distinct certified solutions of `R` certified to be
real, as `solutions(R; only_real = true)` does with their imaginary parts.
"""
real_solutions(R::CertificationOutcome)::Vector{Vector{Float64}} =
    Vector{Float64}[real.(s) for s in solutions(R; only_real = true)]

"""
    CertificationStatistics

The counts of a [`CertificationResult`](@ref), an
[`IteratorCertificationResult`](@ref) or a [`DistinctCertifiedSolutions`](@ref),
produced by [`statistics`](@ref). The fields `candidates`, `certified`,
`uncertified`, `duplicates`, `solutions` and `real` are what
[`ncandidates`](@ref), [`ncertified`](@ref), [`nuncertified`](@ref),
[`nduplicates`](@ref), [`nsolutions`](@ref) and [`nreal`](@ref) return.
"""
struct CertificationStatistics
    candidates::Int
    certified::Int
    uncertified::Int
    duplicates::Int
    solutions::Int
    real::Int
end

"""
    statistics(R) -> CertificationStatistics

Return every count of the certification outcome `R` at once.
"""
statistics(R::CertificationOutcome)::CertificationStatistics = CertificationStatistics(
    ncandidates(R), ncertified(R), nuncertified(R), nduplicates(R), nsolutions(R),
    nreal(R),
)

function show_counts(io::IO, R::CertificationOutcome)
    s = statistics(R)
    println(
        io, "• ", s.candidates, " candidates (", s.certified, " certified, ",
        s.uncertified, " uncertified)",
    )
    println(io, "• ", s.duplicates, " duplicates")
    print(io, "• ", s.solutions, " distinct certified solutions (", s.real, " real)")
    return
end
