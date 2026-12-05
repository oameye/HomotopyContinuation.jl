using Test
using HomotopyContinuation:
    inf_norm, inf_distance, euclidean_norm, euclidean_distance,
    WeightedNorm, weighted_norm, weighted_distance

@testset "norms of finite vectors" begin
    x = ComplexF64[3 + 4im, -1, 2im]
    y = ComplexF64[0, 1, -2im]
    w = WeightedNorm(3)
    @test inf_norm(x) == 5.0
    @test inf_distance(x, y) == 5.0
    @test weighted_norm(x, w) == 5.0
    @test weighted_distance(x, y, w) == 5.0
    @test euclidean_norm(x) ≈ sqrt(30.0)
    @test inf_norm([1.0e-300, -2.0e-300]) == 2.0e-300
    @test inf_norm([1.0e300, -2.0e300]) == 2.0e300
end

@testset "a NaN coordinate yields a NaN norm" begin
    for i in 1:3
        x = ComplexF64[1, 2, 3]
        x[i] = complex(NaN, 0.0)
        y = zeros(ComplexF64, 3)
        w = WeightedNorm(3)
        @test isnan(inf_norm(x))
        @test isnan(inf_distance(x, y))
        @test isnan(inf_distance(y, x))
        @test isnan(weighted_norm(x, w))
        @test isnan(weighted_distance(x, y, w))
        @test isnan(euclidean_norm(x))
        @test isnan(euclidean_distance(x, y))
    end
    @test isnan(inf_norm([1.0, NaN, 2.0]))
    @test isnan(inf_norm([Inf, NaN]))
    @test isnan(inf_norm([NaN, Inf]))
    @test isnan(inf_norm([1.0e300, NaN]))
    @test isnan(inf_norm([1.0e-300, NaN]))
    @test inf_norm([1.0, Inf, 2.0]) == Inf
end

@testset "norm kernels check their arguments" begin
    w = WeightedNorm(3)
    @test inf_norm(Float64[]) === 0.0
    @test inf_distance(ComplexF64[], ComplexF64[]) === 0.0
    @test_throws DimensionMismatch inf_distance([1.0, 5.0, 7.0], [1.0])
    @test_throws DimensionMismatch weighted_norm([1.0, 2.0], w)
    @test_throws DimensionMismatch weighted_distance([1.0, 2.0, 3.0], [1.0], w)
    @test_throws DimensionMismatch weighted_distance([1.0, 2.0], [1.0, 2.0], w)
end
