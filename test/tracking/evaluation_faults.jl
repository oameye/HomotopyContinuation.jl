using Test
using HomotopyContinuation
using HomotopyContinuation: AbstractHomotopy
import HomotopyContinuation: evaluate!, evaluate_and_jacobian!, taylor!

# Custom homotopies tracking x³ = 1 + 7t from x = 2 at t = 1 to x = 1 at t = 0,
# each with one evaluation fault injected along the path. A transient fault must
# cost the tracker a rejected step, not the path.

cube_taylor(tx, K) =
    sum(tx[1][i] * tx[1][j] * tx[1][K - i - j] for i in 0:K for j in 0:(K - i))

# The residual carries a deterministic perturbation of size 1e-9, so a corrected
# point is not accurate to machine precision and the corrector recomputes its
# accuracy from a fresh residual-only evaluation. The first such evaluation
# below t = 0.9 returns NaN.
mutable struct FreshResidualNaNOnce <: AbstractHomotopy
    fired::Int
end
Base.size(::FreshResidualNaNOnce) = (1, 1)
noisy_cube(x, t) = x^3 - (1 + 7t) + 1.0e-9 * sin(1.0e7 * real(x))
function evaluate!(u, H::FreshResidualNaNOnce, x, t)
    u[1] = noisy_cube(x[1], t)
    if real(t) < 0.9 && eltype(x) == ComplexF64 && H.fired == 0
        u[1] = complex(NaN)
        H.fired += 1
    end
    return nothing
end
function evaluate_and_jacobian!(u, U, ::FreshResidualNaNOnce, x, t)
    u[1] = noisy_cube(x[1], t)
    U[1, 1] = 3x[1]^2
    return nothing
end
function taylor!(u, ::Val{K}, ::FreshResidualNaNOnce, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    return nothing
end

# The second Jacobian evaluation of the first Newton correction, which is at the
# first Newton iterate, returns a nearly vanishing Jacobian, so that iterate's
# Newton update overflows.
mutable struct NearSingularJacobianOnce <: AbstractHomotopy
    last_t::ComplexF64
    calls_at_t::Int
    fired::Int
end
Base.size(::NearSingularJacobianOnce) = (1, 1)
function evaluate!(u, ::NearSingularJacobianOnce, x, t)
    u[1] = x[1]^3 - (1 + 7t)
    return nothing
end
function evaluate_and_jacobian!(u, U, H::NearSingularJacobianOnce, x, t)
    u[1] = x[1]^3 - (1 + 7t)
    U[1, 1] = 3x[1]^2
    H.calls_at_t = t == H.last_t ? H.calls_at_t + 1 : 1
    H.last_t = t
    if H.calls_at_t == 2 && H.fired == 0 && real(t) < 1
        U[1, 1] = 1.0e-300
        H.fired += 1
    end
    return nothing
end
function taylor!(u, ::Val{K}, ::NearSingularJacobianOnce, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    return nothing
end

track_cube(H, tracker_options = TrackerOptions()) = only(
    path_results(
        solve(
            H, [ComplexF64[2]],
            Continuation(; tracker_options, show_progress = false), Serial(),
        ),
    ),
)

@testset "Transient evaluation faults during tracking" begin
    @testset "a NaN fresh residual rejects the step instead of accepting NaN accuracy" begin
        H = FreshResidualNaNOnce(0)
        path = track_cube(H, TrackerOptions(; extended_precision = false))
        @test H.fired == 1
        @test is_success(path)
        @test !isnan(accuracy(path))
        @test only(solution(path)) ≈ 1 atol = 1.0e-8
    end

    @testset "an overflowing Newton update shrinks the step instead of ending the path" begin
        H = NearSingularJacobianOnce(NaN, 0, 0)
        path = track_cube(H)
        @test H.fired == 1
        @test is_success(path)
        @test rejected_steps(path) >= 1
        @test only(solution(path)) ≈ 1 atol = 1.0e-12
    end
end
