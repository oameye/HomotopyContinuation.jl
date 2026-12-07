# Allocation and streaming budgets for retargeting, sweep steps, and
# `ResultIterator` (#24 / #34).
#
# Every measurement runs inside a typed function after warmup so testset-scope
# boxing is not charged to the measured call. Exact-zero checks on `track!`
# require Julia >= 1.11 where `FSVec` is fixed-size and allocation counters are
# task-local.

using Test
using DynamicPolynomials: @polyvar
using Random: MersenneTwister
using HomotopyContinuation
using HomotopyContinuation: start_parameters!, target_parameters!

alloc_start_parameters(H, p) = @allocated start_parameters!(H, p)
alloc_target_parameters(H, q) = @allocated target_parameters!(H, q)
alloc_set_parameters(H, p, q) = @allocated set_parameters!(H, p, q)
alloc_set_subspaces(H, V, W) = @allocated set_subspaces!(H, V, W)

function retarget_and_track!(tracker, H, p, q, x)
    set_parameters!(H, p, q)
    return track!(tracker, x)
end

alloc_retarget_and_track(tracker, H, p, q, x) =
    @allocated retarget_and_track!(tracker, H, p, q, x)

alloc_iterate_first(ri) = @allocated iterate(ri)
alloc_iterate_next(ri, st) = @allocated iterate(ri, st)
alloc_collect(ri) = @allocated collect(ri)
alloc_sweep(F, starts, p0, targets, alg) = @allocated solve(F, starts, p0, targets, alg, Serial())

@testset "Retargeting, sweep-step, and ResultIterator budgets" begin
    @polyvar x y a b c
    F = System(
        [x^2 + y^2 - a, b * x + c * y - 1];
        variables = [x, y], parameters = [a, b, c],
    )
    rng = MersenneTwister(0x2401)
    p0 = randn(rng, ComplexF64, 3)
    p1 = randn(rng, ComplexF64, 3)
    p2 = randn(rng, ComplexF64, 3)
    starts = solutions(
        solve(fix_parameters(F, p0), TotalDegree(; seed = UInt32(1), show_progress = false), Serial()),
    )
    x0 = starts[1]

    @testset "Parameter homotopy retargeting (zero allocations)" begin
        H = ParameterHomotopy(F, p0, p1)
        H_chart = on_affine_chart(H, randn(rng, ComplexF64, 2))

        alloc_start_parameters(H, p2)
        alloc_target_parameters(H, p2)
        alloc_set_parameters(H, p0, p1)
        alloc_start_parameters(H_chart, p2)
        alloc_target_parameters(H_chart, p2)
        alloc_set_parameters(H_chart, p0, p1)

        @test alloc_start_parameters(H, p2) == 0
        @test alloc_target_parameters(H, p2) == 0
        @test alloc_set_parameters(H, p0, p1) == 0
        @test alloc_start_parameters(H_chart, p2) == 0
        @test alloc_target_parameters(H_chart, p2) == 0
        @test alloc_set_parameters(H_chart, p0, p1) == 0
    end

    @testset "Retarget + track! single sweep step" begin
        H = ParameterHomotopy(F, p0, p1)
        tr = Tracker(H)
        eg = EndgameTracker(H)

        retarget_and_track!(tr, H, p0, p1, x0)
        retarget_and_track!(eg, H, p0, p1, x0)

        a_tr = alloc_retarget_and_track(tr, H, p0, p2, x0)
        a_eg = alloc_retarget_and_track(eg, H, p0, p2, x0)
        if VERSION >= v"1.11"
            @test a_tr == 0
            @test a_eg == 0
        else
            @test a_tr <= 1024
            @test a_eg <= 1024
        end
    end

    @testset "Sweep marginal per-target allocation budget" begin
        targets1 = [p1]
        targets10 = [randn(rng, ComplexF64, 3) for _ in 1:10]
        alg = Sweep(; seed = UInt32(1), show_progress = false)

        alloc_sweep(F, starts, p0, targets1, alg)
        alloc_sweep(F, starts, p0, targets10, alg)

        a1 = alloc_sweep(F, starts, p0, targets1, alg)
        a10 = alloc_sweep(F, starts, p0, targets10, alg)
        marginal = div(a10 - a1, 9)
        # Reusing the worker keeps each additional target well below worker setup cost.
        @test marginal <= 16_384
        @test a10 < 5 * a1
    end

    @testset "Subspace homotopy retargeting budgets" begin
        @polyvar u v w
        Fsurf = System([u^2 + v^2 + w^2 - 1]; variables = [u, v, w])
        L0 = rand_subspace(rng, 3; codim = 2)
        L1 = rand_subspace(rng, 3; codim = 2)
        L2 = rand_subspace(rng, 3; codim = 2)

        for make_H in (
                (g) -> IntrinsicSubspaceHomotopy(Fsurf, L0, L1; gamma = g),
                (g) -> ExtrinsicSubspaceHomotopy(Fsurf, L0, L1; gamma = g),
            )
            H_unit = make_H(1)
            alloc_set_subspaces(H_unit, L0, L1)
            alloc_set_subspaces(H_unit, L0, L2)
            alloc_target_parameters(H_unit, L1)
            alloc_target_parameters(H_unit, L2)
            if VERSION >= v"1.11"
                @test alloc_set_subspaces(H_unit, L0, L1) == 0
                @test alloc_target_parameters(H_unit, L2) == 0
            else
                @test alloc_set_subspaces(H_unit, L0, L1) <= 1024
                @test alloc_target_parameters(H_unit, L2) <= 1024
            end

            H_gamma = make_H(ComplexF64(0.6, 0.8))
            alloc_set_subspaces(H_gamma, L0, L1)
            alloc_set_subspaces(H_gamma, L0, L2)
            alloc_target_parameters(H_gamma, L1)
            alloc_target_parameters(H_gamma, L2)
            # `target_parameters!` keeps the already-rotated start subspace and hits the cache.
            if VERSION >= v"1.11"
                @test alloc_target_parameters(H_gamma, L2) == 0
            else
                @test alloc_target_parameters(H_gamma, L2) <= 1024
            end
            # `set_subspaces!` with non-unit gamma rotates `start` once, then hits the cache.
            @test alloc_set_subspaces(H_gamma, L0, L1) <= 32_768
            # Uncached retarget computes one Grassmannian SVD in bounded memory.
            L_fresh = rand_subspace(rng, 3; codim = 2)
            @test alloc_target_parameters(H_gamma, L_fresh) <= 128_000
        end
    end

    @testset "ResultIterator streaming and first-result contract" begin
        starts4 = [copy(x0) for _ in 1:4]
        starts256 = [copy(x0) for _ in 1:256]

        # Warmup compilation before measuring fresh iterators.
        ri_warm = result_iterator(F, starts4, p0, p1)
        _, st_warm = iterate(ri_warm)
        iterate(ri_warm, st_warm)
        collect(ri_warm)

        ri4 = result_iterator(F, starts4, p0, p1)
        ri256 = result_iterator(F, starts256, p0, p1)

        first4 = alloc_iterate_first(ri4)
        first256 = alloc_iterate_first(ri256)
        @test first256 <= 65_536
        # First-result cost is independent of total path count (4 vs 256).
        @test first256 <= first4 + 1024

        pr1, st1 = iterate(ri256)
        @test path_number(pr1) == 1
        @test is_success(pr1)

        _, st4 = iterate(ri4)
        next4 = alloc_iterate_next(ri4, st4)
        next256 = alloc_iterate_next(ri256, st1)
        @test next256 <= 2048
        @test next256 <= next4 + 256

        pr2, _ = iterate(ri256, st1)
        @test path_number(pr2) == 2
        @test is_success(pr2)

        full256 = alloc_collect(ri256)
        # Advancing one path must stay far below materializing the whole start set.
        @test first256 * 5 < full256
        @test next256 * 100 < full256

        # Total-degree streaming: 81 Bezout paths, advancing one path stays O(1).
        @polyvar z[1:4]
        F4 = System(
            [
                z[1]^3 + z[2] - 1,
                z[2]^3 + z[3] - 2,
                z[3]^3 + z[4] - 3,
                z[4]^3 + z[1] - 4,
            ];
            variables = z,
        )
        ri_td_warm = result_iterator(F4, TotalDegree(; seed = UInt32(1)))
        _, st_td_warm = iterate(ri_td_warm)
        iterate(ri_td_warm, st_td_warm)

        ri_td = result_iterator(F4, TotalDegree(; seed = UInt32(1)))
        @test length(ri_td) == 81
        td_first = alloc_iterate_first(ri_td)
        @test td_first <= 65_536
        pr_td, st_td = iterate(ri_td)
        @test path_number(pr_td) == 1
        td_next = alloc_iterate_next(ri_td, st_td)
        @test td_next <= 2048
    end
end
