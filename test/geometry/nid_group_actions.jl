using Test, Random
using HomotopyContinuation
using HomotopyContinuation: TrackerOptions, linear_subspace,
    is_linear, dim, EquationSorting
using DynamicPolynomials: @polyvar
import MultivariatePolynomials as MP

function rand_poly(T, vars, d; homogeneous = false)
    monos = homogeneous ? MP.monomials(vars, d) : MP.monomials(vars, 0:d)
    return sum(randn(T) * m for m in monos)
end
rand_poly(vars, d; homogeneous = false) = rand_poly(Float64, vars, d; homogeneous = homogeneous)

# The first stage `Decomposition` builds by default, with `options` added.
decomposition_regeneration(; options...) = Regeneration(;
    endgame_options = EndgameOptions(;
        max_endgame_steps = 100, max_endgame_extended_steps = 100,
        singular_accuracy = 1.0e-10,
    ),
    show_progress = false, options...,
)


@testset "Regeneration preserves witness cardinality under monodromy group actions" begin
    @var a b c
    F = System([a^2 + b^2 + c^2 - 4, a + b + c]; variables = [a, b, c])

    seen = Ref{Union{Nothing, Vector{ComplexF64}}}(nothing)
    function collapse_to_first(p)
        seen[] === nothing && (seen[] = collect(ComplexF64, p))
        return (seen[]::Vector{ComplexF64},)
    end

    plain = Monodromy(; trace_test = true, show_progress = false, warning = false)
    symmetric = Monodromy(;
        trace_test = true, show_progress = false, warning = false,
        group_actions = collapse_to_first,
        equivalence_classes = true,
    )

    expected = degree.(
        solve(
            F,
            Regeneration(;
                monodromy = plain, seed = UInt32(0x1234), show_progress = false,
            ),
        )
    )
    @test expected == [2]

    seen[] = nothing
    got = degree.(
        solve(
            F,
            Regeneration(;
                monodromy = symmetric, seed = UInt32(0x1234), show_progress = false,
            ),
        )
    )
    @test got == expected
end

@testset "NID preserves unresolved witness points" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    # Exact complete witness set of V(xy): x + y = 1 meets the two
    # irreducible lines at (1,0) and (0,1).
    L = LinearSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(F, L, [ComplexF64[1, 0], ComplexF64[0, 1]])
    @test degree(W) == 2

    N = solve(
        W,
        Decomposition(; max_iters = 0, warning = false, seed = UInt32(0x92)),
        Serial(),
    )
    @test N isa NumericalIrreducibleDecomposition
    all_sets = witness_sets(N)
    @test all(
        Wi -> irreducibility(Wi) == Irreducibility.UNKNOWN,
        Iterators.flatten(values(all_sets)),
    )
    @test sum(degree, Iterators.flatten(values(all_sets)); init = 0) == degree(W)
    @test isempty(irreducible_components(N))
    @test ncomponents(N) == 0
    @test isempty(degrees(N))
    @test sum(degree, Iterators.flatten(values(unresolved_witness_sets(N))); init = 0) == degree(W)
    @test unresolved_degree(N) == degree(W)
    @test occursin("unresolved", sprint(show, N))
end

@testset "Decomposition tracks with the tracker options of its Monodromy" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    L = LinearSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(F, L, [ComplexF64[1, 0], ComplexF64[0, 1]])
    decompose(max_steps) = solve(
        W,
        Decomposition(;
            monodromy = Monodromy(;
                tracker_options = TrackerOptions(; max_steps),
                show_progress = false, warning = false,
            ),
            warning = false, seed = UInt32(0x92),
        ),
        Serial(),
    )
    @test unresolved_degree(decompose(10_000)) == 0
    @test return_code(decompose(10_000)) == DecompositionCode.TRACE_TEST_PASSED
    # A loop that may take a single step never closes, so nothing is resolved.
    starved = decompose(1)
    @test unresolved_degree(starved) == degree(W)
    @test return_code(starved) == DecompositionCode.TRACE_TEST_INCONCLUSIVE
    @test return_code(starved; dims = [0]) == DecompositionCode.TRACE_TEST_PASSED
    @test occursin("TRACE_TEST_INCONCLUSIVE", sprint(show, starved))
end

@testset "a superset short of a point fails its trace test" begin
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    W = solve(F, Witness(; seed = UInt32(0x92), show_progress = false), Serial())
    half = WitnessSet(F, linear_subspace(W), solutions(W)[1:1])
    for seed in (UInt32(0x92), UInt32.(1:20)...)
        N = solve(half, Decomposition(; warning = false, seed), Serial())
        @test return_code(N) == DecompositionCode.TRACE_TEST_FAILED
    end
    @test return_code(solve(W, Decomposition(; seed = UInt32(0x92)), Serial())) ==
        DecompositionCode.TRACE_TEST_PASSED
end

@testset "undecided queries alone add no empty witness set" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    L = LinearSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(
        F, L, [ComplexF64[1, 0], ComplexF64[0, 1]]; undecided_queries = 2, lost_paths = 1,
    )
    N = solve(W, Decomposition(; seed = UInt32(0x92)), Serial())
    @test all(V -> degree(V) > 0, Iterators.flatten(values(witness_sets(N))))
    @test unresolved_degree(N) == 0
    @test undecided_queries(N) == 2
    @test nlost_paths(N) == 1
end

@testset "Decomposition preserves component identity under nested monodromy group actions" begin
    @var a b c
    F = System([a * (a^2 + b^2 + c^2 - 1)])

    seen = Ref{Union{Nothing, Vector{ComplexF64}}}(nothing)
    function collapse_to_first(p)
        seen[] === nothing && (seen[] = collect(ComplexF64, p))
        return (seen[]::Vector{ComplexF64},)
    end

    plain = Monodromy(; trace_test = true, show_progress = false, warning = false)
    symmetric = Monodromy(;
        trace_test = true, show_progress = false, warning = false,
        group_actions = collapse_to_first,
        equivalence_classes = true,
    )

    sorted_degrees(N) = Dict(d => sort(ds) for (d, ds) in degrees(N))

    N_plain = solve(
        F,
        Decomposition(
            decomposition_regeneration(); monodromy = plain, seed = UInt32(0x1234),
        ),
    )
    @test ncomponents(N_plain) == 2
    @test sorted_degrees(N_plain) == Dict(2 => [1, 2])

    seen[] = nothing
    N_symmetric = solve(
        F,
        Decomposition(
            decomposition_regeneration(); monodromy = symmetric, seed = UInt32(0x1234),
        ),
    )
    @test ncomponents(N_symmetric) == ncomponents(N_plain)
    @test sorted_degrees(N_symmetric) == sorted_degrees(N_plain)
end
