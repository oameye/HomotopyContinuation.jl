using Test
using HomotopyContinuation
using DynamicPolynomials: @polyvar
using Random: MersenneTwister

# Every worker evaluates on its own tapes around kernels lowered once. A tape
# shared between two workers would race, so threaded results would drift from
# the serial run of the same seed.
@testset "threaded workers share no tape" begin
    @polyvar x[1:5]
    katsura = [
        [
            sum(x[abs(l) + 1] * x[abs(m - l) + 1] for l in -4:4 if abs(m - l) <= 4) -
                x[m + 1] for m in 0:3
        ];
        x[1] + 2 * sum(x[2:5]) - 1
    ]
    ntasks = min(2, Threads.nthreads())

    @testset "$mode" for mode in (
            CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL,
        )
        F = System(katsura; compile = mode)
        alg = TotalDegree(; seed = UInt32(0x5eed), show_progress = false)
        serial = path_results(solve(F, alg, Serial()))
        threaded = path_results(solve(F, alg, Threaded(ntasks)))
        @test path_number.(threaded) == path_number.(serial)
        @test isequal(solution.(threaded), solution.(serial))
        @test steps.(threaded) == steps.(serial)

        copies = [copy(F) for _ in 1:ntasks]
        rng = MersenneTwister(7)
        points = [randn(rng, ComplexF64, 5) for _ in 1:500]
        reference = [jacobian(F, p) for p in points]
        concurrent = fetch.([Threads.@spawn([jacobian(G, p) for p in points]) for G in copies])
        @test all(isequal(reference), concurrent)
    end

    @testset "polyhedral" begin
        alg = Polyhedral(; seed = UInt32(0x5eed), show_progress = false)
        F = System(katsura)
        serial = path_results(solve(F, alg, Serial()))
        threaded = path_results(solve(F, alg, Threaded(ntasks)))
        @test isequal(solution.(threaded), solution.(serial))
    end
end
