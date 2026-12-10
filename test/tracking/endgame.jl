using Test
using HomotopyContinuation
using DynamicPolynomials: @polyvar

include("../helpers/test_systems.jl")

@testset "Endgame behavior" begin
    @testset "multiple roots expose multiplicity and winding" begin
        @polyvar x

        quadratic = solve(
            System([(x - 10)^2]),
            TotalDegree(; seed = UInt32(0xabcd), show_progress = false),
        )
        @test nresults(quadratic) == 1
        @test nsingular(quadratic) == 1
        @test multiplicity(only(results(quadratic; singularity = Singularity.SINGULAR))) == 2
        @test any(path -> winding_number(path) == 2, path_results(quadratic))

        sextic = solve(
            System([(x - 10)^6]),
            TotalDegree(; seed = UInt32(0x6006), show_progress = false),
        )
        @test count(path -> winding_number(path) == 6, path_results(sextic)) >= 4
    end

    @testset "the winding number of a triple root is 3" begin
        @polyvar x
        result = solve(
            System([(x - 10)^3 * (x - 1)]),
            TotalDegree(; seed = UInt32(3), show_progress = false),
            Serial(),
        )
        paths = path_results(result)
        @test all(is_success, paths)
        triple = filter(path -> abs(solution(path)[1] - 10) < 1.0e-4, paths)
        simple = filter(path -> abs(solution(path)[1] - 1) < 1.0e-8, paths)
        @test length(triple) == 3
        @test length(simple) == 1
        @test all(path -> winding_number(path) == 3, triple)
        @test multiplicity(only(results(result; singularity = Singularity.SINGULAR))) == 3
        @test is_nonsingular(only(simple))
    end

    @testset "a coordinate that stays constant does not block a double root" begin
        @polyvar x y
        # y - 1 is also the total-degree start equation, so y is exactly 1 on
        # every path and its derivatives vanish identically.
        for c in (2, 3, -1.5), seed in UInt32.(1:3)
            for F in (System([(x - c)^2, y - 1]), System([(x - c)^2 + (y - 1), y - 1]))
                result = solve(F, TotalDegree(; seed = seed, show_progress = false), Serial())
                @test count(is_success, path_results(result)) == 2
                @test all(p -> winding_number(p) == 2, path_results(result))
                @test nsingular(result) == 1
                @test solution(only(results(result; singularity = Singularity.SINGULAR))) ≈ [c, 1] atol = 1.0e-6
            end
        end
    end

    @testset "double roots are not mistaken for spurious endpoints" begin
        @polyvar u
        # At a double root both H and its Jacobian are pure rounding noise, so a
        # residual measured against the Jacobian row size is noise over noise.
        for c in (1.5, 3, -1.5, 10, 2 + 1im), seed in UInt32.(1:10)
            result = solve(System([(u - c)^2]), TotalDegree(; seed = seed, show_progress = false))
            @test count(is_success, path_results(result)) == 2
            @test nat_infinity(result) == 0
            @test nsingular(result) == 1
        end
    end

    @testset "an invalid singular start never enters the endgame" begin
        @polyvar x y
        G = System([x^2 - 1, y^2 - 1])
        F = System([x^2 - 4, y^2 - 9])
        # At (2, 0) the row 2y of G's Jacobian vanishes and G does not vanish.
        result = solve(
            G, F, [ComplexF64[2, 0]],
            Continuation(; seed = UInt32(0x52), show_progress = false),
            Serial(),
        )
        path = only(path_results(result))

        @test is_failed(path)
        @test !is_success(path)
        @test return_code(path) == PathResultCode.PATH_TERMINATED_INVALID_START_SINGULAR_JACOBIAN
        @test !is_singular(path) && !is_at_infinity(path)
        @test steps(path) == 0
        @test last_path_point(path) == (ComplexF64[2, 0], 1.0)
        @test nfailed(result) == 1
        @test nsolutions(result) == 0
        @test nsingular(result) == 0
        @test nat_infinity(result) == 0
    end

    @testset "paths at infinity are distinguished from finite solutions" begin
        @polyvar x y
        result = solve(
            System(
                [
                    2.3x^2 + 1.2y^2 + 3x - 2y + 3,
                    2.3x^2 + 1.2y^2 + 5x + 2y - 5,
                ],
            ),
            TotalDegree(; seed = UInt32(0x1f1f), show_progress = false),
        )
        @test count(is_success, path_results(result)) == 2
        @test nat_infinity(result) == 2
        @test nfailed(result) == 0
    end

    @testset "max_coord_growth bounds the growth demanded of a diverging coordinate" begin
        # z = p⁻³ has valuation -3, so the at-infinity test asks for growth
        # 256³ ≈ 1.7e7 capped at max_coord_growth.
        @var z p
        F = System([z * p^3 - 1]; variables = [z], parameters = [p])
        diverge(max_coord_growth) = only(
            path_results(
                solve(
                    F, [ComplexF64[1]], ComplexF64[1], ComplexF64[0],
                    Continuation(;
                        seed = UInt32(0x56),
                        endgame_options = EndgameOptions(; max_coord_growth),
                        show_progress = false,
                    ),
                    Serial(),
                ),
            ),
        )
        capped = diverge(100.0)
        uncapped = diverge(1.0e8)
        @test is_at_infinity(capped)
        @test is_at_infinity(uncapped)
        @test valuation(uncapped)[1] ≈ -3 atol = 1.0e-3
        @test steps(uncapped) > steps(capped)
        @test abs(only(solution(uncapped))) > 100 * abs(only(solution(capped)))
    end

    @testset "max_coord_growth below the floor of 20 still lowers the demand" begin
        # z = p^(-1/4) grows by 256^(1/4) = 4 while p shrinks by 256, under the
        # floor of 20, so max_coord_growth alone sets the demand once it is below 20.
        # min_cond_growth = 0 leaves the coordinate growth as the binding test.
        @var z p
        F = System([z^4 * p - 1]; variables = [z], parameters = [p])
        diverge(max_coord_growth) = only(
            path_results(
                solve(
                    F, [ComplexF64[1]], ComplexF64[1], ComplexF64[0],
                    Continuation(;
                        seed = UInt32(0x56),
                        endgame_options = EndgameOptions(;
                            max_coord_growth, min_cond_growth = 0.0,
                        ),
                        show_progress = false,
                    ),
                    Serial(),
                ),
            ),
        )
        paths = diverge.([2.0, 5.0, 10.0, 20.0])
        @test all(is_at_infinity, paths)
        norms = [abs(only(solution(path))) for path in paths]
        @test issorted(norms) && allunique(norms)
        @test issorted(steps.(paths))
    end

    @testset "winding-number family remains trackable" begin
        for d in 2:2:6
            @testset "d=$d" begin
                @polyvar x y
                a = [0.257, -0.139, -1.73, -0.199, 1.79, -1.32]
                f1 = (a[1] * x^d + a[2] * y) * (a[3] * x + a[4] * y) + 1
                f2 = (a[1] * x^d + a[2] * y) * (a[5] * x + a[6] * y) + 1
                result = solve(
                    System([f1, f2]),
                    TotalDegree(;
                        seed = UInt32(0x1000 + d),
                        show_progress = false,
                    ),
                )
                @test count(is_success, path_results(result)) == d + 1
            end
        end
    end

    @testset "Hyperbolic 6,6 singular roots" begin
        @polyvar x z
        y = 1
        F = System(
            [
                0.75x^4 + 1.5x^2 * y^2 - 2.5x^2 * z^2 + 0.75y^4 -
                    2.5y^2 * z^2 + 0.75z^4,
                10x^2 * z + 10y^2 * z - 6z^3,
            ],
        )
        result = solve(F, TotalDegree(; seed = UInt32(1), show_progress = false))

        @test count(is_success, path_results(result)) == 12
        @test count(path -> winding_number(path) == 3, path_results(result)) == 12
        @test nresults(result) == 2
        @test nsingular(result) == 2
        @test all(path -> multiplicity(path) == 6, results(result; singularity = Singularity.SINGULAR))
    end

    @testset "singular and nonsingular roots are partitioned correctly" begin
        @polyvar x y
        z = 1
        F = System(
            [
                x^2 + 2y^2 + 2im * y * z,
                (18 + 3im) * x * y + 7im * y^2 - (3 - 18im) * x * z -
                    14y * z - 7im * z^2,
            ],
        )
        result = solve(
            F,
            TotalDegree(; seed = UInt32(12345), show_progress = false),
        )
        @test nresults(result) == 2
        @test nsingular(result) == 1
        @test nnonsingular(result) == 1
    end

    @testset "at_infinity_check governs at-infinity labelling of a large endpoint residual" begin
        @var x
        F = System([x^2 - 2])
        run_with(at_infinity_check) = path_results(
            solve(
                F,
                TotalDegree(;
                    seed = UInt32(1),
                    tracker_options = TrackerOptions(; extended_precision = false),
                    endgame_options = EndgameOptions(;
                        max_residual = 1.0e-17, at_infinity_check,
                    ),
                    show_progress = false,
                ),
                Serial(),
            ),
        )

        labelled = run_with(true)
        @test all(is_at_infinity, labelled)

        unlabelled = run_with(false)
        @test all(is_failed, unlabelled)
        @test !any(is_at_infinity, unlabelled)
        @test all(p -> return_code(p) == PathResultCode.PATH_TERMINATED_ACCURACY, unlabelled)
    end

    @testset "only_nonsingular is respected on rejected steps" begin
        @polyvar z
        result = solve(
            System([(z - 2)^3]),
            TotalDegree(;
                seed = UInt32(1),
                endgame_options = EndgameOptions(; only_nonsingular = true),
                show_progress = false,
            ),
            Serial(),
        )
        @test all(path -> winding_number(path) == 0, path_results(result))
    end

    @testset "singular endgame preserves inner accuracy-limit failure codes" begin
        @polyvar x
        # Tight singular_max_accuracy forces give-up on the 6-fold root; paths whose
        # inner tracker hit the accuracy limit must keep PATH_TERMINATED_ACCURACY
        # instead of being reported as PATH_TERMINATED_MAX_STEPS.
        result = solve(
            System([(x - 10)^6]),
            TotalDegree(;
                seed = UInt32(0x6006),
                endgame_options = EndgameOptions(; singular_max_accuracy = 1.0e-9),
                show_progress = false,
            ),
            Serial(),
        )
        paths = path_results(result)
        singular_acc = count(
            p -> return_code(p) == PathResultCode.PATH_TERMINATED_ACCURACY &&
                winding_number(p) == 6,
            paths,
        )
        @test singular_acc >= 3
    end

    @testset "a zero or underflowing endpoint Jacobian is singular with infinite condition" begin
        @var x y t
        H_sq = Homotopy(
            [(x - 1)^2 + (t + 1.0e-200) * (x - 1), (y - 1)^2 + (t + 1.0e-200) * (y - 1)],
            t,
        )
        H_tall = Homotopy(
            [
                (x - 1)^2 + (t + 1.0e-200) * (x - 1),
                (y - 1)^2 + (t + 1.0e-200) * (y - 1),
                (x - 1) * (y - 1),
            ],
            t,
        )
        for H in (H_sq, H_tall)
            path = track(
                EndgameTracker(H; options = EndgameOptions(; only_nonsingular = true)),
                [1.0, 1.0],
            )
            @test is_success(path)
            @test is_singular(path)
            @test !isnan(condition_jacobian(path))
            @test isinf(condition_jacobian(path))
        end
    end

    @testset "a give-up salvages a singular estimate only at a singular endpoint" begin
        @polyvar x y
        # The origin has intersection multiplicity 5, so five of the six total-degree paths
        # end there; two of them stop on the step-size limit after a converged estimate.
        # With singular_cond = Inf no endpoint counts as singular, so those two must fail.
        F = System([x^2 - y^3, x * y])
        for seed in UInt32.(1:3)
            paths = path_results(solve(F, TotalDegree(; seed, show_progress = false)))
            @test count(p -> is_success(p) && is_singular(p), paths) == 5

            strict = path_results(
                solve(
                    F,
                    TotalDegree(;
                        seed,
                        endgame_options = EndgameOptions(; singular_cond = Inf),
                        show_progress = false,
                    ),
                ),
            )
            @test count(is_success, strict) < 5
            @test all(p -> !is_success(p) || winding_number(p) == 3, strict)
        end
    end

    @testset "cyclic 7 has 924 solutions" begin
        polys, vars, _ = cyclic_system(7)
        F = System(polys; variables = vars)

        td = solve(F, TotalDegree(; seed = UInt32(1), show_progress = false))
        @test npaths(td) == 5040
        @test nsolutions(td) == 924

        @test mixed_volume(F) == 924
        ph = solve(F, Polyhedral(; seed = UInt32(1), show_progress = false))
        @test npaths(ph) == 924
        @test nsolutions(ph) == 924
    end
end
