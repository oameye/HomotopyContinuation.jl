# Guard against specialization of tracking code (`src/tracking/`) on user
# system identity, problem dimension, symbolic front end, or compile mode.
#
# After warming up through the shared `workloads/` corpus, solving fresh
# systems across varying identities, dimensions (n = 2, 3, 4), front ends
# (`@polyvar` vs `@var`), compile modes, and routes must not compile any new
# `Core.MethodInstance` in `src/tracking/`.

using Test
using HomotopyContinuation
using LinearAlgebra: cond
using Random: MersenneTwister

include(joinpath(dirname(dirname(@__DIR__)), "workloads", "workloads.jl"))

const REPOSITORY = dirname(dirname(@__DIR__))

const BASE_TRACKING_EXTS = (
    Base.iterate,
    Base.show,
    Base.size,
    Base.getindex,
    Base.IteratorSize,
    Base.eltype,
    Base.IndexStyle,
    cond,
)

function tracking_specializations()::Set{Core.MethodInstance}
    mis = Set{Core.MethodInstance}()
    seen = Set{Method}()
    function scan(fn)
        for m in methods(fn)
            m.module === HomotopyContinuation && m ∉ seen || continue
            path = replace(relpath(string(m.file), REPOSITORY), '\\' => '/')
            startswith(path, "src/tracking/") || continue
            push!(seen, m)
            for mi in Base.specializations(m)
                mi isa Core.MethodInstance && Base.isdispatchtuple(mi.specTypes) &&
                    push!(mis, mi)
            end
        end
        return nothing
    end
    for name in names(HomotopyContinuation; all = true)
        isdefined(HomotopyContinuation, name) || continue
        scan(getfield(HomotopyContinuation, name))
    end
    for fn in BASE_TRACKING_EXTS
        scan(fn)
    end
    return mis
end

function check_no_new_tracking_mis(f)
    before = tracking_specializations()
    f()
    after = tracking_specializations()
    added = sort!(collect(setdiff(after, before)); by = string)
    if !isempty(added)
        @info "unexpected new tracking MethodInstances" added = map(string, added)
    end
    return @test isempty(added)
end

const WARMUP_WORKLOADS = (
    :total_degree_interpreted_serial,
    :total_degree_compiled_serial,
    :total_degree_compiled_all_serial,
    :total_degree_interpreted_threaded,
    :polyhedral_interpreted_serial,
    :polyhedral_compiled_all_serial,
    :parameter_interpreted_serial,
    :expression_frontend,
    :overdetermined_total_degree,
    :singular_endgame,
    :subspace_continuation_intrinsic,
    :subspace_continuation_extrinsic,
    :monodromy_serial,
    :tracker_track,
    :endgame_tracker_track,
    :newton_standard,
    :newton_extended_underdetermined,
    :symbolic_homotopy_solve,
)

for w in WARMUP_WORKLOADS
    Workloads.run(w)
end

const BASELINE_MIS = tracking_specializations()

@testset "Tracking MethodInstance specialization invariance" begin
    @test !isempty(BASELINE_MIS)

    @testset "system identity (n = 2)" begin
        @polyvar x y
        F = System([x^3 - y^2 + 2x - 1, x^2 * y + y^3 - 3]; variables = [x, y])
        check_no_new_tracking_mis() do
            solve(F, TotalDegree(; seed = UInt32(11), show_progress = false), Serial())
        end
        check_no_new_tracking_mis() do
            solve(F, Polyhedral(; seed = UInt32(11), show_progress = false), Serial())
        end
    end

    @testset "problem dimension (n = 2, 3, 4)" begin
        @polyvar u[1:3]
        F3 = System(
            [u[1]^2 + u[2] - 1, u[2]^2 + u[3] - 2, u[3]^2 + u[1] - 3];
            variables = u,
        )
        check_no_new_tracking_mis() do
            solve(F3, TotalDegree(; seed = UInt32(12), show_progress = false), Serial())
        end
        check_no_new_tracking_mis() do
            solve(F3, Polyhedral(; seed = UInt32(12), show_progress = false), Serial())
        end

        @polyvar v[1:4]
        F4 = System(
            [
                v[1]^2 + v[2] - 1,
                v[2]^2 + v[3] - 2,
                v[3]^2 + v[4] - 3,
                v[4]^2 + v[1] - 4,
            ];
            variables = v,
        )
        check_no_new_tracking_mis() do
            solve(F4, TotalDegree(; seed = UInt32(13), show_progress = false), Serial())
        end
        check_no_new_tracking_mis() do
            solve(F4, Polyhedral(; seed = UInt32(13), show_progress = false), Serial())
        end

        # Overdetermined at higher dimension (4x3)
        F_over = System(
            [u[1]^2 - 1, u[2]^2 - 1, u[3]^2 - 1, u[1] * u[2] * u[3] - 1];
            variables = u,
        )
        check_no_new_tracking_mis() do
            solve(F_over, TotalDegree(; seed = UInt32(14), show_progress = false), Serial())
        end
    end

    @testset "front end (@polyvar vs @var Expression)" begin
        @var a b c
        Fe3 = System(
            [a^2 + b - 1, b^2 + c - 2, c^2 + a - 3];
            variables = [a, b, c],
        )
        check_no_new_tracking_mis() do
            solve(Fe3, TotalDegree(; seed = UInt32(15), show_progress = false), Serial())
        end

        @var d[1:4]
        Fe4 = System(
            [
                d[1]^2 + d[2] - 1,
                d[2]^2 + d[3] - 2,
                d[3]^2 + d[4] - 3,
                d[4]^2 + d[1] - 4,
            ];
            variables = d,
        )
        check_no_new_tracking_mis() do
            solve(Fe4, Polyhedral(; seed = UInt32(16), show_progress = false), Serial())
        end
    end

    @testset "compile modes (INTERPRETED, COMPILED, COMPILED_ALL)" begin
        @var a b c
        eqs = [a^2 + 2b - 1, b^2 + 3c - 2, c^2 + a - 3]
        for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)
            F = System(eqs; variables = [a, b, c], compile = mode)
            check_no_new_tracking_mis() do
                solve(F, TotalDegree(; seed = UInt32(17), show_progress = false), Serial())
            end
        end
    end

    @testset "parameter, subspace, monodromy, and threaded routes (n = 3)" begin
        @polyvar x[1:3] p[1:3]
        Fp = System(
            [x[1]^2 - p[1], x[2]^2 - p[2], x[3]^2 - p[3]];
            variables = x, parameters = p,
        )
        check_no_new_tracking_mis() do
            solve(
                Fp,
                [ComplexF64[1.0, 1.0, 1.0]],
                ComplexF64[1.0, 1.0, 1.0],
                ComplexF64[2.0, 3.0, 4.0],
                Continuation(; seed = UInt32(18), show_progress = false),
                Serial(),
            )
        end

        check_no_new_tracking_mis() do
            solve(
                Fp,
                Monodromy(; target_solutions_count = 4, seed = UInt32(19), show_progress = false),
                Serial(),
            )
        end

        Fsurf = System([x[1]^2 + x[2]^2 + x[3]^2 - 5]; variables = x)
        rng = MersenneTwister(20)
        L₀ = rand_subspace(rng, 3; codim = 2)
        L₁ = rand_subspace(rng, 3; codim = 2)
        starts = solutions(solve(Fsurf, L₀, TotalDegree(; seed = UInt32(20), show_progress = false), Serial()))
        for coords in (SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC)
            check_no_new_tracking_mis() do
                solve(
                    Fsurf, starts, L₀, L₁,
                    Continuation(; coords = coords, seed = UInt32(20), show_progress = false),
                    Serial(),
                )
            end
        end

        @polyvar u[1:3]
        F3 = System(
            [u[1]^2 + u[2] - 1, u[2]^2 + u[3] - 2, u[3]^2 + u[1] - 3];
            variables = u,
        )
        check_no_new_tracking_mis() do
            solve(F3, TotalDegree(; seed = UInt32(21), show_progress = false), Threaded(1))
        end

        @var s[1:3] t
        H = Homotopy(
            [s[1]^2 - (1 + t), s[2]^2 - (2 + t), s[3]^2 - (3 + t)], t;
            variables = s,
        )
        check_no_new_tracking_mis() do
            solve(
                H, [ComplexF64[sqrt(2), sqrt(3), 2.0]],
                Continuation(; seed = UInt32(22), show_progress = false),
                Serial(),
            )
        end
    end
end
