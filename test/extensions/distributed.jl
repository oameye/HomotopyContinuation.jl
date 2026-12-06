using Test
using HomotopyContinuation
using DynamicPolynomials: @polyvar
using Distributed: Distributed, addprocs, rmprocs, workers, remotecall_eval
using Random: seed!
using Serialization: serialize, deserialize

function same_path_semantics(a, b)
    pa, pb = path_results(a), path_results(b)
    length(pa) == length(pb) || return false
    npaths(a) == npaths(b) || return false
    nsolutions(a) == nsolutions(b) || return false
    nfailed(a) == nfailed(b) || return false
    nat_infinity(a) == nat_infinity(b) || return false
    seed(a) == seed(b) || return false

    for (u, v) in zip(pa, pb)
        sprint(show, MIME("text/plain"), u) == sprint(show, MIME("text/plain"), v) ||
            return false
        path_number(u) == path_number(v) || return false
        is_success(u) == is_success(v) || return false
        is_success(u) == is_success(v) || return false
        is_at_infinity(u) == is_at_infinity(v) || return false
        is_excess_solution(u) == is_excess_solution(v) || return false
        is_singular(u) == is_singular(v) || return false
        is_real(u) == is_real(v) || return false
        winding_number(u) == winding_number(v) || return false
        multiplicity(u) == multiplicity(v) || return false
        steps(u) == steps(v) || return false
        accepted_steps(u) == accepted_steps(v) || return false
        rejected_steps(u) == rejected_steps(v) || return false
        isequal(solution(u), solution(v)) || return false
        isequal(start_solution(u), start_solution(v)) || return false
        isequal(last_path_point(u), last_path_point(v)) || return false
        isequal(accuracy(u), accuracy(v)) || return false
        isequal(residual(u), residual(v)) || return false
        isequal(condition_jacobian(u), condition_jacobian(v)) || return false
        isequal(valuation(u), valuation(v)) || return false
    end
    return true
end

_entry_result(entry::Result) = entry
_entry_result(entry::Tuple) = entry[1]

function same_sweep_semantics(a, b)
    length(a) == length(b) || return false
    return all(same_path_semantics(_entry_result(a[k]), _entry_result(b[k])) for k in eachindex(a))
end

include("../helpers/solution_sets.jl")

@testset "Distributed executor public behavior" begin
    @polyvar x y z a b

    F = System([x^3 + y^2 - 2x * y + 1, x * y^2 - 3x + 2y - 1])
    F_over = System([x^2 + y^2 - 1, x * y - 1 // 4, x - y + 1 // 10])
    F_param = System([x^2 + y^2 - a, x * y - b]; parameters = [a, b])
    F_curve = System([x^2 + y^2 + z^2 - 1, x + y + z])

    @testset "no worker process" begin
        @test workers() == [Distributed.myid()]
        err = try
            solve(F, TotalDegree(; seed = UInt32(99), show_progress = false), DistributedExecutor())
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("found no processes to track on", err.msg)
        @test_throws ArgumentError DistributedExecutor(; ntasks = 0)
        @test_throws ArgumentError DistributedExecutor(; batch_size = 0)
    end

    pids = addprocs(2; exeflags = ["--project=$(Base.active_project())", "-t2"])
    remotecall_eval(Main, pids, :(using HomotopyContinuation))

    try
        lockstep = DistributedExecutor([pids[1]]; ntasks = 1)

        @testset "TotalDegree parity" begin
            alg = TotalDegree(; seed = UInt32(99), show_progress = false)
            serial = solve(F, alg, Serial())
            @test nsolutions(serial) > 0
            for exec in (
                    DistributedExecutor(),
                    DistributedExecutor(; batch_size = 1),
                    DistributedExecutor(; ntasks = 1),
                    lockstep,
                )
                @test same_path_semantics(serial, solve(F, alg, exec))
            end
        end

        @testset "driver-side early stop" begin
            full = solve(F, TotalDegree(; seed = UInt32(99), show_progress = false), Serial())
            stopped = solve(
                F,
                TotalDegree(;
                    seed = UInt32(99), show_progress = false,
                    early_stop_callback = _ -> true,
                ),
                DistributedExecutor(; batch_size = 1),
            )
            @test 0 < npaths(stopped) < npaths(full)
            @test nfailed(stopped) == 0
            @test length(path_results(stopped)) == npaths(stopped)

            for stop in (_ -> true, pr -> real(solution(pr)[1]) < 0)
                alg = TotalDegree(;
                    seed = UInt32(99), show_progress = false, early_stop_callback = stop,
                )
                serial = solve(F, alg, Serial())
                @test npaths(serial) < npaths(full)
                for exec in (
                        DistributedExecutor(),
                        DistributedExecutor(; batch_size = 1),
                        lockstep,
                    )
                    @test same_path_semantics(serial, solve(F, alg, exec))
                end
            end
        end

        @testset "overdetermined and composition" begin
            alg_over = TotalDegree(; seed = UInt32(31), show_progress = false)
            serial_over = solve(F_over, alg_over, Serial())
            @test same_path_semantics(serial_over, solve(F_over, alg_over, DistributedExecutor()))

            C = System([x + y, x - 2]) ∘ System([y^2 + 2x + 3, x - 1])
            alg_comp = TotalDegree(; seed = UInt32(17), show_progress = false)
            serial_comp = solve(C, alg_comp, Serial())
            @test same_path_semantics(serial_comp, solve(C, alg_comp, DistributedExecutor()))
        end

        @testset "variable groups" begin
            @polyvar u v s t
            alg = TotalDegree(; seed = UInt32(23), show_progress = false)
            for G in (
                    System([u * s - 2, u^2 - 4]; variable_groups = [[u], [s]]),
                    System(
                        [u * s - 2v * t, u^2 - 4 * v^2];
                        variable_groups = [[u, v], [s, t]],
                    ),
                    System(
                        [(u^2 - 4 * v^2) * (u * s - v * t), u * s - v * t, u^2 - v^2];
                        variable_groups = [[u, v], [s, t]],
                    ),
                )
                serial = solve(G, alg, Serial())
                @test nsolutions(serial) == 2
                @test same_path_semantics(serial, solve(G, alg, DistributedExecutor()))
            end
        end

        @testset "Polyhedral parity" begin
            alg = Polyhedral(; seed = UInt32(99), show_progress = false)
            serial = solve(F, alg, Serial())
            @test nsolutions(serial) > 0
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1))
                @test same_path_semantics(serial, solve(F, alg, exec))
            end
        end

        p₀ = ComplexF64[3.0, 0.5]
        starts = solutions(
            solve(
                System([x^2 + y^2 - 3.0, x * y - 0.5]),
                TotalDegree(; seed = UInt32(7), show_progress = false),
                Serial(),
            ),
        )

        @testset "continuation routes" begin
            q = ComplexF64[2.3, 0.9]
            opts = (; seed = UInt32(55), show_progress = false)

            serial = solve(F_param, starts, p₀, q, Continuation(; opts...), Serial())
            @test length(starts) == 4
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1))
                @test same_path_semantics(
                    serial,
                    solve(F_param, starts, p₀, q, Continuation(; opts...), exec),
                )
            end

            G = fix_parameters(F_param, p₀)
            H = fix_parameters(F_param, q)
            serial_target = solve(G, H, starts, Continuation(; opts...), Serial())
            @test nsolutions(serial_target) == 4
            @test same_path_semantics(
                serial_target,
                solve(G, H, starts, Continuation(; opts...), DistributedExecutor()),
            )

            hom = ParameterHomotopy(F_param, p₀, q)
            serial_hom = solve(hom, starts, Continuation(; opts...), Serial())
            @test same_path_semantics(
                serial_hom,
                solve(hom, starts, Continuation(; opts...), DistributedExecutor()),
            )
        end

        seed!(0x51ce)
        V = rand_subspace(3; codim = 1)
        W = rand_subspace(3; codim = 1)
        starts_V = solutions(
            solve(
                F_curve,
                V,
                TotalDegree(; seed = UInt32(3), show_progress = false),
                Serial(),
            ),
        )

        @testset "subspace continuation" begin
            @test length(starts_V) == 2
            for coords in (SubspaceCoords.EXTRINSIC, SubspaceCoords.INTRINSIC)
                opts = (; coords = coords, seed = UInt32(8), show_progress = false)
                serial = solve(F_curve, starts_V, V, W, Continuation(; opts...), Serial())
                @test same_path_semantics(
                    serial,
                    solve(F_curve, starts_V, V, W, Continuation(; opts...), DistributedExecutor()),
                )
            end
        end

        @testset "parameter and subspace sweeps" begin
            targets = [ComplexF64[2.0 + 0.1k, 0.4 + 0.05k] for k in 1:7]
            opts = (; seed = UInt32(55), show_progress = false)
            serial = solve(F_param, starts, p₀, targets, Sweep(; opts...), Serial())
            @test length(serial) == length(targets)
            for exec in (
                    DistributedExecutor(),
                    DistributedExecutor(; batch_size = 1),
                    DistributedExecutor(; batch_size = 3),
                    lockstep,
                )
                @test same_sweep_semantics(
                    serial,
                    solve(F_param, starts, p₀, targets, Sweep(; opts...), exec),
                )
            end

            subspace_targets = [rand_subspace(3; codim = 1) for _ in 1:5]
            subspace_opts = (; seed = UInt32(8), show_progress = false)
            serial_subspace =
                solve(F_curve, starts_V, V, subspace_targets, Sweep(; subspace_opts...), Serial())
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 3), lockstep)
                @test same_sweep_semantics(
                    serial_subspace,
                    solve(
                        F_curve, starts_V, V, subspace_targets,
                        Sweep(; subspace_opts...), exec,
                    ),
                )
            end
        end

        @testset "membership and witness moves" begin
            wseed = UInt32(0x5eed)
            W = solve(F_curve, Witness(; seed = wseed, show_progress = false), Serial())
            P = [solutions(W); [randn(3) for _ in 1:3]]
            alg = Membership(; seed = wseed, show_progress = false)
            expected = membership(P, W, alg, Serial())
            L = rand_subspace(3; codim = 1)
            moved = solutions(solve(W, L, Witness(; seed = wseed, show_progress = false), Serial()))
            trace = trace_test(W, Witness(; seed = wseed), Serial())
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1), lockstep)
                @test membership(P, W, alg, exec) == expected
                @test solutions(
                    solve(W, L, Witness(; seed = wseed, show_progress = false), exec),
                ) == moved
                @test isequal(trace_test(W, Witness(; seed = wseed), exec), trace)
            end
        end

        @testset "monodromy" begin
            G = System(
                [x^2 + y^2 - a^2, x * y - b^3];
                variables = [x, y], parameters = [a, b],
            )
            opts = (;
                seed = UInt32(123), show_progress = false,
                target_solutions_count = 4, max_loops_no_progress = 50,
            )
            serial = solve(G, Monodromy(; opts...), Serial())
            @test nsolutions(serial) == 4

            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1), lockstep)
                r = solve(G, Monodromy(; opts...), exec)
                @test return_code(r) == return_code(serial)
                @test is_heuristic_stop(r) == is_heuristic_stop(serial)
                @test nsolutions(r) == 4
                # Rounds are admitted in job order, so the run is the serial one.
                @test solutions(r) == solutions(serial)
            end

            rperm = solve(
                G,
                Monodromy(; permutations = true, opts...),
                DistributedExecutor(),
            )
            perm = permutations(rperm)
            @test perm == permutations(
                solve(G, Monodromy(; permutations = true, opts...), Serial()),
            )
            @test size(perm, 1) == 4
            for k in axes(perm, 2)
                @test sort(perm[:, k]) == [1, 2, 3, 4]
            end

            Q = System([x^2 + 2y^2 + 3z^2 + x * y - 1]; variables = [x, y, z])
            # Loops of lines through one point of the quadric.
            q0 = ComplexF64[1, 0, 0]
            seed!(0x51ab)
            Lq = rand_subspace(length(q0); dim = 1, through = q0)
            q_opts = (; seed = UInt32(99), show_progress = false)
            serial_q = solve(Q, [q0], Lq, Monodromy(; q_opts...), Serial())
            @test nsolutions(serial_q) == 2 && return_code(serial_q) == MonodromyCode.SUCCESS
            for exec in (DistributedExecutor(), lockstep)
                r = solve(Q, [q0], Lq, Monodromy(; q_opts...), exec)
                @test nsolutions(r) == 2
                @test return_code(r) == MonodromyCode.SUCCESS
                @test has_trace_test(r) && trace_residual(r) < 1.0e-10
                @test solutions(r) == solutions(serial_q)
                @test trace_residual(r) === trace_residual(serial_q)
            end

            # Two steps cannot complete a loop, so every loop fails: it maps its
            # start to no solution, counts as untracked, and the trace sums no path.
            failing = (;
                q_opts..., max_loops_no_progress = 2, permutations = true,
                tracker_options = TrackerOptions(; max_steps = 2),
            )
            serial_failing = solve(Q, [q0], Lq, Monodromy(; failing...), Serial())
            @test nsolutions(serial_failing) == 1
            @test all(iszero, permutations(serial_failing; reduced = false))
            @test occursin("• 0 tracked loops", sprint(show, serial_failing))
            for exec in (DistributedExecutor(), lockstep)
                r = solve(Q, [q0], Lq, Monodromy(; failing...), exec)
                @test nsolutions(r) == 1
                @test all(is_success, path_results(r))
                @test return_code(r) == return_code(serial_failing) ==
                    MonodromyCode.HEURISTIC_STOP
                @test permutations(r; reduced = false) ==
                    permutations(serial_failing; reduced = false)
                @test occursin("• 0 tracked loops", sprint(show, r))
            end

            timed = solve(
                G,
                Monodromy(;
                    seed = UInt32(123), show_progress = false, timeout = 0.0,
                    target_solutions_count = 4, max_loops_no_progress = 50,
                ),
                DistributedExecutor(),
            )
            @test return_code(timed) != MonodromyCode.SUCCESS
            @test !is_heuristic_stop(timed)
            @test return_code(timed) == MonodromyCode.TIMEOUT
        end

        # One seeded problem per tracking route: every executor admits the same
        # paths, solutions and return codes.
        @testset "every route agrees on Serial, Threaded and Distributed" begin
            opts = (; seed = UInt32(41), show_progress = false)
            td = TotalDegree(; opts...)
            cont = Continuation(; opts...)
            q = ComplexF64[2.3, 0.9]
            F_cone = System([x^2 + y^2 - 2z^2]; variables = [x, y, z])
            seed!(0x9a7e)
            V_lin = rand_subspace(3; codim = 1, linear = true)
            W_lin = rand_subspace(3; codim = 1, linear = true)
            W_aff = rand_subspace(3; codim = 1)
            starts_cone = solutions(solve(F_cone, V_lin, td, Serial()))
            @test length(starts_cone) == 2
            hom = ParameterHomotopy(F_param, p₀, q)
            routes = [
                "total degree" => exec -> solve(F, td, exec),
                "squared up" => exec -> solve(F_over, td, exec),
                "projective" => exec -> solve(System([x^2 + y^2 - z^2, x * y - z^2]), td, exec),
                "sliced" => exec -> solve(F_curve, V, td, exec),
                "variable groups" => exec -> solve(
                    System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]]), td, exec,
                ),
                "polyhedral" => exec -> solve(F, Polyhedral(; opts...), exec),
                "parameter" => exec -> solve(F_param, starts, p₀, q, cont, exec),
                "start and target" => exec -> solve(
                    fix_parameters(F_param, p₀), fix_parameters(F_param, q), starts, cont, exec,
                ),
                "homotopy" => exec -> solve(hom, starts, cont, exec),
                "intrinsic subspace" => exec -> solve(
                    F_curve, starts_V, V, W_aff,
                    Continuation(; coords = SubspaceCoords.INTRINSIC, opts...), exec,
                ),
                "extrinsic subspace" => exec -> solve(
                    F_curve, starts_V, V, W_aff,
                    Continuation(; coords = SubspaceCoords.EXTRINSIC, opts...), exec,
                ),
                "extrinsic subspace on a chart" => exec -> solve(
                    F_cone, starts_cone, V_lin, W_lin,
                    Continuation(; coords = SubspaceCoords.EXTRINSIC, opts...), exec,
                ),
            ]
            for (name, run) in routes
                serial = run(Serial())
                @test npaths(serial) > 0
                @test same_path_semantics(serial, run(Threaded()))
                @test same_path_semantics(serial, run(DistributedExecutor()))
            end
            # A build function crosses to a worker process by reference, so only
            # the local executors run it.
            build = () -> ParameterHomotopy(F_param, p₀, q)
            serial = solve(build, starts, cont, Serial())
            @test same_path_semantics(serial, solve(build, starts, cont, Threaded()))
            @test same_path_semantics(serial, solve(hom, starts, cont, Serial()))
        end

        @testset "public error reporting" begin
            alg = TotalDegree(; seed = UInt32(99), show_progress = false)
            bare = addprocs(1; exeflags = ["--project=$(Base.active_project())"])
            try
                err = try
                    solve(F, alg, DistributedExecutor(bare))
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin("does not have HomotopyContinuation loaded", err.msg)
            finally
                rmprocs(bare)
            end

            err = try
                solve(
                    F_param,
                    starts,
                    p₀,
                    [ComplexF64[1.0]],
                    Sweep(; seed = UInt32(1), show_progress = false),
                    DistributedExecutor(),
                )
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("length", err.msg)
        end

        @testset "a lost process ends a monodromy run with an error" begin
            lost = addprocs(2; exeflags = ["--project=$(Base.active_project())"])
            try
                remotecall_eval(Main, lost, :(using HomotopyContinuation))
                @var u[1:3]
                parts = [dense_poly(u, 3; coeff_name = Symbol(:k, i)) for i in 1:3]
                G = System(
                    [first(part) for part in parts];
                    variables = u,
                    parameters = reduce(vcat, [last(part) for part in parts]),
                )
                # Without the lost process this runs until the timeout.
                endless = Monodromy(;
                    seed = UInt32(3), show_progress = false,
                    max_loops_no_progress = 10^6, timeout = 120.0,
                )
                task = @async solve(G, endless, DistributedExecutor(lost))
                sleep(10.0)
                @test !istaskdone(task)
                Distributed.remotecall(exit, last(lost))
                @test timedwait(() -> istaskdone(task), 60.0) == :ok
                @test istaskfailed(task)
                @test task.exception isa Distributed.ProcessExitedException
            finally
                rmprocs(filter(in(workers()), lost))
            end
        end
    finally
        rmprocs(pids)
    end
end
