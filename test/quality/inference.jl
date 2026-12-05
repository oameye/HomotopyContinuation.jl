using Test, Random
using CommonSolve: CommonSolve
using HomotopyContinuation
using DynamicPolynomials: @polyvar

@testset "public constructors infer" begin
    @testset "Monodromy" begin
        @inferred Monodromy(; show_progress = false)
        @inferred Monodromy(; max_loops_no_progress = 3, show_progress = false)
        @inferred Witness(Monodromy(; show_progress = false); dim = 1)
    end

    @testset "rand_subspace" begin
        @test @inferred(rand_subspace(3; dim = 1)) isa LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(ComplexF64, 3; dim = 1)) isa
            LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(Float64, 3; dim = 1)) isa LinearSubspace{Float64}
        @test @inferred(rand_subspace(Random.default_rng(), 3; codim = 1)) isa
            LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(Random.default_rng(), Float64, 3; codim = 1)) isa
            LinearSubspace{Float64}

        @polyvar x y z
        @test @inferred(rand_subspace([x, y, z]; dim = 1)) isa LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(Float64, [x, y, z]; dim = 1)) isa
            LinearSubspace{Float64}
    end
end

# Every shape of a total-degree solve (square, squared up, projective, variable
# groups) tracks one route, so `init` returns one concrete cache type.
@testset "total-degree init infers" begin
    @polyvar x y z
    alg = TotalDegree(; show_progress = false)
    for F in (
            System([x^2 + y - 1, x * y - 0.5]),
            System([x^2 + y - 1, x * y - 0.5, x - y^2]; variables = [x, y]),
            System([x^2 + y^2 - z^2, x * y - z^2]),
            System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]]),
        )
        @test @inferred(CommonSolve.init(F, alg, Serial())) !== nothing
        @test @inferred(CommonSolve.init(F, alg, Threaded())) !== nothing
    end
end
