using Test, Random
using HomotopyContinuation
using DynamicPolynomials: @polyvar

@test Threads.nthreads() > 1

include("../helpers/solution_sets.jl")

@testset "Monodromy" begin
    @testset "find_start_pair" begin
        Random.seed!(0xf00d)
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        pair = find_start_pair(F)
        @test pair.found
        @test abs(pair.x[1]^2 + pair.x[2]^2 - pair.p[1]) < 1.0e-10
        @test abs(pair.x[1] + pair.x[2] - pair.p[2]) < 1.0e-10

        @polyvar q[1:2]
        G = System(
            [y[1]^2 * q[1]^2 + y[2] * q[2]^3 - 1, y[1] + y[2] - q[1]];
            variables = y,
            parameters = q,
        )
        pair2 = find_start_pair(G)
        @test pair2.found
        @test abs(pair2.x[1]^2 * pair2.p[1]^2 + pair2.x[2] * pair2.p[2]^3 - 1) < 1.0e-8
        @test abs(pair2.x[1] + pair2.x[2] - pair2.p[1]) < 1.0e-8

        @polyvar u
        pair3 = find_start_pair(System([u^2 - 4]; variables = [u]))
        @test pair3.found
        @test isempty(pair3.p)
        @test abs(pair3.x[1]^2 - 4) < 1.0e-8
    end

    @testset "known two-sheeted family and permutations" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )

        result = solve(
            F,
            Monodromy(; permutations = true, seed = UInt32(4242), show_progress = false),
            Serial(),
        )
        @test nsolutions(result) == 2
        @test return_code(result) == MonodromyCode.SUCCESS || is_heuristic_stop(result)
        for x in solutions(result)
            p0 = base_point(result)
            @test abs(x[1]^2 + x[2]^2 - p0[1]) < 1.0e-8
            @test abs(x[1] + x[2] - p0[2]) < 1.0e-8
        end

        @test !has_trace_test(result)
        @test_throws ArgumentError trace_residual(result)

        perm = permutations(result)
        @test size(perm, 1) == 2
        @test all(j -> sort(perm[:, j]) == [1, 2], axes(perm, 2))
        @test any(j -> perm[:, j] == [2, 1], axes(perm, 2))

        counted = solve(
            F,
            Monodromy(; target_solutions_count = 2, seed = UInt32(7), show_progress = false),
            Serial(),
        )
        @test nsolutions(counted) == 2
        @test return_code(counted) == MonodromyCode.SUCCESS
        @test return_code(counted) == MonodromyCode.SUCCESS
    end

    @testset "public start-solution routes" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        p0 = ComplexF64[3, 1]
        base = solve(
            System([y[1]^2 + y[2]^2 - 3, y[1] + y[2] - 1]; variables = y),
            TotalDegree(; seed = UInt32(5), show_progress = false),
        )
        @test nsolutions(base) == 2

        from_result = solve(
            F,
            base,
            p0,
            Monodromy(; target_solutions_count = 2, seed = UInt32(5), show_progress = false),
            Serial(),
        )
        @test nsolutions(from_result) == 2

        from_one = solve(
            F,
            [solutions(base)[1]],
            p0,
            Monodromy(;
                target_solutions_count = 2,
                max_loops_no_progress = 50,
                seed = UInt32(5),
                show_progress = false,
            ),
            Serial(),
        )
        @test nsolutions(from_one) == 2
    end

    @testset "group actions change orbit counting, not the solved fiber" begin
        @polyvar u q
        F = System([u^2 - q]; variables = [u], parameters = [q])

        quotient = solve(
            F,
            [[2.0 + 0im]],
            [4.0 + 0im],
            Monodromy(;
                group_actions = s -> ([-s[1]],),
                seed = UInt32(100),
                show_progress = false,
            ),
            Serial(),
        )
        ordinary = solve(
            F,
            [[2.0 + 0im]],
            [4.0 + 0im],
            Monodromy(; seed = UInt32(100), show_progress = false),
            Serial(),
        )

        @test nsolutions(quotient) == 1
        @test nsolutions(ordinary) == 2
        @test all(x -> abs(x[1]^2 - 4) < 1.0e-8, solutions(ordinary))
    end

    @testset "subspace monodromy and trace test" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        by_monodromy(; kwargs...) = Witness(
            Monodromy(; show_progress = false);
            seed = UInt32(99), show_progress = false, kwargs...,
        )
        W = solve(Q, by_monodromy(; dim = 2), Serial())
        @test W isa WitnessSet
        @test degree(W) == 2
        @test dim(W) == 2
        @test return_code(W) == WitnessSetCode.SUCCESS
        @test trace_residual(trace_test(W)) < 1.0e-8
        for x in solutions(W)
            @test abs(x[1]^2 + 2x[2]^2 + 3x[3]^2 + x[1] * x[2] - 1) < 1.0e-8
        end
        @test degree(solve(Q, by_monodromy(; codim = 1), Serial())) == 2

        @test_throws ArgumentError solve(Q, by_monodromy(; dim = 1), Serial())
        @test_throws ArgumentError Witness(Monodromy())
        @test_throws ArgumentError Monodromy(; unique_points_rtol = NaN)
        @test_throws ArgumentError Monodromy(; unique_points_rtol = "invalid")
        @test_throws ArgumentError solve(Q, Monodromy(; show_progress = false), Serial())
    end

    @testset "a trace that summed no path does not stop the run" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        # Two steps cannot reach the halfway subspace, so every loop fails before
        # it contributes to the trace.
        algorithm = Witness(
            Monodromy(;
                show_progress = false, max_loops_no_progress = 2,
                tracker_options = TrackerOptions(; max_steps = 2),
            );
            dim = 2, seed = UInt32(99), show_progress = false,
        )
        for exec in (Serial(), Threaded())
            W = @test_logs (:warn, r"HEURISTIC_STOP") solve(Q, algorithm, exec)
            @test degree(W) == 1
            @test return_code(W) == WitnessSetCode.MONODROMY_STOPPED
        end
    end

    @testset "a passing trace outranks the heuristic stop" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        W = solve(
            Q,
            Witness(
                Monodromy(; show_progress = false);
                dim = 2, seed = UInt32(99), show_progress = false,
            ),
            Serial(),
        )
        # The start set is complete, so the first generation finds nothing new and
        # passes the trace; the heuristic fires at the same check.
        algorithm = Monodromy(;
            seed = UInt32(5), show_progress = false, max_loops_no_progress = 1,
        )
        for exec in (Serial(), Threaded())
            r = solve(Q, solutions(W), linear_subspace(W), algorithm, exec)
            @test return_code(r) == MonodromyCode.SUCCESS
            @test nsolutions(r) == 2
        end
    end

    @testset "a seeded run is the same on Serial and Threaded" begin
        @polyvar x[1:3] a[1:3, 1:3] b[1:3]
        q = [
            x[1]^2 + 2x[2] * x[3] - 3x[3]^2 + x[1] * x[2],
            2x[2]^2 - x[1] * x[3] + x[3]^2 + 3x[1]^2,
            x[3]^2 + x[1] * x[2] - 2x[2]^2 + x[1]^2 * x[3],
        ]
        F = System(
            [q[i] + sum(a[i, j] * x[j] for j in 1:3) + b[i] for i in 1:3];
            variables = x, parameters = [vec(a); b],
        )
        algorithm = Monodromy(;
            seed = UInt32(4242), show_progress = false, permutations = true,
        )
        serial = solve(F, algorithm, Serial())
        @test nsolutions(serial) > 2
        for exec in (Threaded(), Threaded(1))
            r = solve(F, algorithm, exec)
            @test return_code(r) == return_code(serial)
            @test solutions(r) == solutions(serial)
            @test permutations(r) == permutations(serial)
        end

        @polyvar z[1:3]
        Q = System([z[1]^3 + 2z[2]^2 * z[3] + 3z[3]^3 + z[1] * z[2] - 1]; variables = z)
        W = solve(
            Q,
            Witness(
                Monodromy(; show_progress = false);
                dim = 2, seed = UInt32(99), show_progress = false,
            ),
            Serial(),
        )
        L = linear_subspace(W)
        start = solutions(W)[1:1]
        sub = Monodromy(; seed = UInt32(8), show_progress = false)
        serial_sub = solve(Q, start, L, sub, Serial())
        threaded_sub = solve(Q, start, L, sub, Threaded())
        @test return_code(threaded_sub) == return_code(serial_sub)
        @test solutions(threaded_sub) == solutions(serial_sub)
        @test trace_residual(threaded_sub) === trace_residual(serial_sub)
    end

    # An interrupt reaches a run only where it waits for its tasks, which a run on
    # one thread never does.
    @testset "an interrupt stops a threaded run promptly" begin
        @var u[1:3]
        parts = [dense_poly(u, 3; coeff_name = Symbol(:k, i)) for i in 1:3]
        F = System(
            [first(part) for part in parts];
            variables = u, parameters = reduce(vcat, [last(part) for part in parts]),
        )
        solve(
            F, Monodromy(; seed = UInt32(3), target_solutions_count = 4, show_progress = false),
            Threaded(),
        )
        # Without the interrupt this runs until the timeout.
        endless = Monodromy(;
            seed = UInt32(3), show_progress = false, max_loops_no_progress = 10^6,
            timeout = 60.0,
        )
        t₀ = time()
        task = @async solve(F, endless, Threaded())
        sleep(1.0)
        @test !istaskdone(task)
        istaskdone(task) || schedule(task, InterruptException(); error = true)
        r = fetch(task)
        @test return_code(r) == MonodromyCode.INTERRUPTED
        @test time() - t₀ < 20
    end

    @testset "Serial and Threaded recover the same four-sheeted fiber" begin
        @polyvar y[1:2] q[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - q[1]^2, y[1] * y[2] - q[2]^3];
            variables = y,
            parameters = q,
        )
        algorithm = Monodromy(;
            seed = UInt32(123),
            show_progress = false,
            target_solutions_count = 4,
            max_loops_no_progress = 50,
        )
        serial = solve(F, algorithm, Serial())
        threaded = solve(F, algorithm, Threaded())

        @test nsolutions(serial) == nsolutions(threaded) == 4
        for x in solutions(serial)
            @test any(y -> maximum(abs.(x .- y)) < 1.0e-8, solutions(threaded))
        end
    end

    @testset "solution completeness" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        result = solve(
            F,
            Monodromy(; target_solutions_count = 2, seed = UInt32(21), show_progress = false),
            Serial(),
        )
        @test verify_solution_completeness(F, result, TraceTest(; show_progress = false)) ==
            Completeness.COMPLETE

        incomplete = verify_solution_completeness(
            F,
            [solutions(result)[1]],
            Vector(base_point(result)),
            TraceTest(; seed = UInt32(1), show_progress = false),
        )
        @test incomplete == Completeness.INCOMPLETE

        s = solutions(result)
        q0 = Vector(base_point(result))
        verdict(sols) = verify_solution_completeness(
            F, sols, q0, TraceTest(; seed = UInt32(1), show_progress = false), Serial(),
        )
        # A repeated point is one witness, not two.
        @test verdict([s[1], s[1]]) == Completeness.INCOMPLETE
        # A non-solution cannot be continued, so the trace is short a summand
        # and no verdict is possible.
        @test verdict([s[1], s[1] .+ 0.3]) == Completeness.INCONCLUSIVE
        # Paths that cannot reach the auxiliary fiber leave no witnesses to test.
        starved = TraceTest(;
            seed = UInt32(1), show_progress = false,
            tracker_options = TrackerOptions(; max_steps = 1),
        )
        @test verify_solution_completeness(F, s, q0, starved, Serial()) ==
            Completeness.INCONCLUSIVE
    end

    @testset "the default completeness verdict holds the trace to 1e-14" begin
        @polyvar x y a b c
        F = System(
            [x^2 + y^2 - 1, a * x + b * y + c]; variables = [x, y], parameters = [a, b, c],
        )
        p = ComplexF64[1, 2, 3]
        # Both roots, each moved off the fiber by 1e-10: a trace residual far
        # above 1e-14 and far below the 1e-6 that stops a monodromy run.
        roots = [
            ComplexF64[-0.6 - 0.8im, -1.2 + 0.4im] .+ 1.0e-10,
            ComplexF64[-0.6 + 0.8im, -1.2 - 0.4im] .+ 1.0e-10,
        ]
        @test verify_solution_completeness(F, roots, p) == Completeness.INCOMPLETE
        # A seed for reproducibility keeps the default tolerance.
        @test verify_solution_completeness(
            F, roots, p, TraceTest(; seed = UInt32(1), show_progress = false),
        ) == Completeness.INCOMPLETE
        loose = TraceTest(; trace_test_tol = 1.0e-6, seed = UInt32(1), show_progress = false)
        @test verify_solution_completeness(F, roots, p, loose) == Completeness.COMPLETE
        @test_throws ArgumentError TraceTest(; trace_test_tol = 0)
        @test_throws ArgumentError TraceTest(; max_loops_no_progress = -1)
    end

    @testset "an incomplete witness set is never reported complete" begin
        @polyvar z[1:3]
        Q = System([z[1]^4 + 2z[2]^4 + 3z[3]^4 + z[1] * z[2] - 1]; variables = z)
        W = solve(Q, Witness(; seed = UInt32(5), show_progress = false))
        L = linear_subspace(W)
        P = solutions(W)
        @test degree(W) == length(P) == 4

        # The trace of the complete set is rounding noise; a strict subset's is not.
        @test trace_residual(trace_test(W, Witness(; seed = UInt32(1)))) < 1.0e-10
        for k in 1:3
            @test trace_residual(trace_test(WitnessSet(Q, L, P[1:k]), Witness(; seed = UInt32(1)))) > 1.0e-6
        end

        incomplete_runs = 0
        for seed in 1:10, loops in (1, 2)
            r = solve(
                Q, [P[1]], L,
                Monodromy(;
                    max_loops_no_progress = loops,
                    seed = UInt32(seed), show_progress = false,
                ),
                Serial(),
            )
            @test nsolutions(r) <= 4
            @test (return_code(r) == MonodromyCode.SUCCESS) == (nsolutions(r) == 4)
            if nsolutions(r) < 4
                incomplete_runs += 1
                @test is_heuristic_stop(r)
                @test trace_residual(r) > 1.0e-6
            end
        end
        # The budget is tight enough that some runs stop short of the fiber.
        @test incomplete_runs >= 1
    end

    @testset "start admission: singular non-roots are rejected, near-roots refined" begin
        @polyvar x p
        F = System([x^2 - p]; variables = [x], parameters = [p])
        run(starts) = solve(
            F, starts, ComplexF64[1],
            Monodromy(;
                target_solutions_count = 2, max_loops_no_progress = 5,
                seed = UInt32(3), show_progress = false,
            ),
            Serial(),
        )

        # x = 0 is not a root of x² - 1 and has a singular derivative.
        rejected = @test_logs (:warn,) run([ComplexF64[0]])
        @test nsolutions(rejected) == 0
        @test return_code(rejected) != MonodromyCode.SUCCESS
        @test return_code(rejected) == MonodromyCode.INVALID_STARTVALUE

        for starts in ([ComplexF64[1.01]], [ComplexF64[0], ComplexF64[1.01]])
            refined = run(starts)
            @test nsolutions(refined) == 2
            @test return_code(refined) == MonodromyCode.SUCCESS
            @test all(s -> abs(s[1]^2 - 1) < 1.0e-10, solutions(refined))
            @test same_solution_set(solutions(refined), [ComplexF64[1], ComplexF64[-1]])
        end
    end

    @testset "trace discriminates a complete slice" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        W = solve(
            Q,
            Witness(
                Monodromy(; show_progress = false);
                dim = 2, seed = UInt32(2), show_progress = false,
            ),
            Serial(),
        )
        @test degree(W) == 2
        @test trace_residual(trace_test(W)) < 1.0e-6
    end

    @testset "loop reuse policies and heuristic stopping" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        for reuse in (ReuseLoops.ALL, ReuseLoops.RANDOM, ReuseLoops.NONE)
            result = solve(
                F,
                Monodromy(;
                    reuse_loops = reuse,
                    target_solutions_count = 2,
                    seed = UInt32(303),
                    show_progress = false,
                ),
                Serial(),
            )
            @test nsolutions(result) == 2
        end

        stopped = solve(
            F,
            Monodromy(;
                max_loops_no_progress = 2,
                seed = UInt32(300),
                show_progress = false,
            ),
            Serial(),
        )
        @test nsolutions(stopped) == 2
        @test is_heuristic_stop(stopped)
        @test return_code(stopped) == MonodromyCode.HEURISTIC_STOP
    end

    @testset "duplicate-check public modes" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )

        heuristic = solve(
            F,
            Monodromy(; target_solutions_count = 2, seed = UInt32(404), show_progress = false),
            Serial(),
        )
        @test nsolutions(heuristic) == 2
        @test_throws ArgumentError ncertified(heuristic)
        @test ndiscarded_uncertified(heuristic) == 0

        @test_throws TypeError Monodromy(; duplicate_check = :certified)
        @test_throws ArgumentError solve(
            F,
            Monodromy(;
                duplicate_check = DuplicateCheck.CERTIFIED,
                show_progress = false,
            ),
            Serial(),
        )
    end
    # The trace sums one path per solution along the newest loop. A stop inside a
    # generation leaves it short, and a short sum is not a trace test.
    @testset "a run stopped inside a generation claims no trace test" begin
        @polyvar x y z
        Q = System([x^4 + y^4 + z^4 + x * y - 1]; variables = [x, y, z])
        q0 = ComplexF64[1, 0, 0]
        Random.seed!(0x51ab)
        L = rand_subspace(3; dim = 1, through = q0)
        opts = (; seed = UInt32(1), show_progress = false)
        full = solve(Q, [q0], L, Monodromy(; opts...), Serial())
        @test nsolutions(full) == 4
        @test has_trace_test(full) && trace_residual(full) < 1.0e-10
        stopped = solve(
            Q, [q0], L, Monodromy(; target_solutions_count = 4, opts...), Serial(),
        )
        @test nsolutions(stopped) == 4
        @test !has_trace_test(stopped)
    end

end
