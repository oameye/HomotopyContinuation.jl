# Predictor for homotopy continuation path tracking.
# Computes Taylor coefficients of the solution path and performs Pade (2,1) prediction.

@enumx PredictionMethod::Int8 begin
    PADE21
    HERMITE
end

"""
    Predictor

Stores Taylor coefficient data and scratch buffers for predicting the next point
along a homotopy continuation path. Uses implicit differentiation of H(x(t),t)=0
to compute Taylor coefficients up to order 3, then applies Pade (2,1) approximation.
"""
mutable struct Predictor
    method::PredictionMethod.T
    const order::Int
    trust_region::Float64
    local_error::Float64
    cond_H_x::Float64
    const tx3::TaylorVector{4, ComplexF64}        # Master storage: rows 1-4 = x0,x1,x2,x3
    const tv2::TaylorVector{3, ComplexF64}        # Scratch for taylor!(Val(2)) calls
    t::ComplexF64
    tx_norm::NTuple{4, Float64}                   # Norms of x0,x1,x2,x3
    const xtemp::FSVec{ComplexF64}                # Scratch for ldiv result
    const u::FSVec{ComplexF64}                     # Scratch for homotopy eval output
    const prev_tx1::TaylorVector{2, ComplexF64}   # Previous [x, dx] for Hermite
    prev_t::ComplexF64
    winding_number::Int
end

function Predictor(m::Int, n::Int)
    return Predictor(
        PredictionMethod.PADE21,
        4,                                             # order
        Inf,                                           # trust_region
        NaN,                                           # local_error
        NaN,                                           # cond_H_x
        TaylorVector{4, ComplexF64}(n),                # tx3
        TaylorVector{3, ComplexF64}(n),                # tv2
        complex(NaN),                                  # t
        (NaN, NaN, NaN, NaN),                          # tx_norm
        FSVec{ComplexF64}(zeros(ComplexF64, n)),        # xtemp
        FSVec{ComplexF64}(zeros(ComplexF64, m)),        # u
        TaylorVector{2, ComplexF64}(n),                # prev_tx1
        complex(NaN),                                  # prev_t
        1,                                             # winding_number
    )
end

"""
    update!(pred, H, x, t, J, norm)

Compute Taylor coefficients of the solution path at `(x, t)` by implicit
differentiation of H(x(t),t) = 0. Stores orders 0-3 in `pred.tx3` and
computes the trust region radius.
"""
function update!(
        pred::Predictor,
        H::HomotopyEvaluator,
        x::FSVec{ComplexF64},
        t::ComplexF64,
        J::Jacobian,
        norm::WeightedNorm,
    )::Nothing
    u = pred.u
    xtemp = pred.xtemp
    n = length(x)

    m = pred.winding_number

    # Save previous Taylor data for Hermite predictor
    if !isnan(pred.t)
        @inbounds for i in 1:n
            pred.prev_tx1.data[1, i] = pred.tx3.data[1, i]
            pred.prev_tx1.data[2, i] = pred.tx3.data[2, i]
        end
        pred.prev_t = pred.t
    end
    pred.t = t

    # -- Order 0: store x --
    @inbounds for i in 1:n
        pred.tx3.data[1, i] = x[i]
    end
    n0 = weighted_norm(x, norm)

    # -- Order 1: dx = -J^{-1} * taylor!(u, Val(1), H, x, t) --
    taylor!(u, Val(1), H, x, t)
    @inbounds for i in eachindex(u)
        u[i] = -u[i]
    end
    LA.ldiv!(xtemp, J, u)
    # Fixed-precision refinement + condition estimate
    δ = refinement_step!(xtemp, J.workspace, u, norm, false)
    pred.cond_H_x = δ / eps()
    # Multi-round mixed-precision refinement for accurate Taylor coefficients
    if δ > 1.0e-10
        iterative_refinement!(xtemp, J.workspace, u, InfNorm(), 1.0e-10, 5)
    end
    @inbounds for i in 1:n
        pred.tx3.data[2, i] = xtemp[i]
    end
    n1 = weighted_norm(xtemp, norm)

    # -- Singular mode: skip orders 2-3, use Hermite in s-plane --
    if m > 1
        pred.tx_norm = (n0, n1, 0.0, 0.0)
        pred.method = PredictionMethod.HERMITE
        τ = n0 / max(n1, 1.0e-30)
        pred.trust_region = isfinite(τ) && τ > 0 ? τ : 1.0
        if isnan(pred.local_error)
            # Hermite-mode bootstrap: seed the initial local-error estimate from
            # the first-derivative scale rather than the Padé trust-region formula.
            pred.local_error = (n1 / max(n0, 1.0e-30))^3
        end
        return nothing
    end

    pred.method = PredictionMethod.PADE21

    # -- Order 2: x2 = -J^{-1} * taylor!(u, Val(2), H, tv2, t) --
    # Populate tv2 with [x0, x1, 0]
    @inbounds for i in 1:n
        pred.tv2.data[1, i] = pred.tx3.data[1, i]
        pred.tv2.data[2, i] = pred.tx3.data[2, i]
        pred.tv2.data[3, i] = zero(ComplexF64)
    end
    taylor!(u, Val(2), H, pred.tv2, t)
    @inbounds for i in eachindex(u)
        u[i] = -u[i]
    end
    LA.ldiv!(xtemp, J, u)
    if δ > 1.0e-10
        iterative_refinement!(xtemp, J.workspace, u, norm, 1.0e-10, 4)
    end
    @inbounds for i in 1:n
        pred.tx3.data[3, i] = xtemp[i]
    end
    n2 = weighted_norm(xtemp, norm)

    # -- Order 3: x3 = -J^{-1} * taylor!(u, Val(3), H, tx3, t) --
    # tx3 already has [x0, x1, x2, ?] -- set row 4 to zero first
    @inbounds for i in 1:n
        pred.tx3.data[4, i] = zero(ComplexF64)
    end
    taylor!(u, Val(3), H, pred.tx3, t)
    @inbounds for i in eachindex(u)
        u[i] = -u[i]
    end
    LA.ldiv!(xtemp, J, u)
    if δ > 1.0e-4
        iterative_refinement!(xtemp, J.workspace, u, norm, 1.0e-4, 3)
    end
    @inbounds for i in 1:n
        pred.tx3.data[4, i] = xtemp[i]
    end
    n3 = weighted_norm(xtemp, norm)

    pred.tx_norm = (n0, n1, n2, n3)

    compute_trust_region!(pred)
    return nothing
end

"""
    compute_trust_region!(pred)

Estimate the trust region radius from the Taylor coefficient magnitudes.
Uses component-wise ratio of successive coefficients.
"""
function compute_trust_region!(pred::Predictor)::Nothing
    n = size(pred.tx3.data, 2)
    tau = Inf
    tol = 1.0e-14

    @inbounds for i in 1:n
        c1 = fast_abs(pred.tx3.data[2, i])  # |x1|
        c2 = fast_abs(pred.tx3.data[3, i])  # |x2|
        c3 = fast_abs(pred.tx3.data[4, i])  # |x3|

        lambda = max(1.0e-6, c1)
        c1n = c1 / lambda
        c2n = c2 / lambda^2
        c3n = c3 / lambda^3

        thresh = tol * max(c1n, c2n, c3n)
        if c1n <= thresh && c2n <= thresh && c3n <= thresh
            continue
        end
        if c2n <= thresh
            continue
        end
        if c3n > thresh
            tau_i = c2n / c3n / lambda
            tau = min(tau, tau_i)
        end
    end

    if !isfinite(tau)
        if pred.tx_norm[3] > 0 && pred.tx_norm[4] > 0
            tau = pred.tx_norm[3] / pred.tx_norm[4]
        else
            # No derivative-based radius is available. A state-magnitude fallback
            # collapses to zero on paths crossing x = 0, which in turn makes the
            # local-error bootstrap infinite. Use the neutral unit radius instead.
            tau = 1.0
        end
    end

    pred.trust_region = isfinite(tau) && tau > 0 ? tau : 1.0
    if isnan(pred.local_error)
        inv_tau = inv(pred.trust_region)
        pred.local_error = (inv_tau * inv_tau)^2
    end
    return nothing
end

"""
    compute_local_error!(pred, x_hat, x, norm, ds)

Compute the local error estimate from the difference between predicted (`x_hat`)
and corrected (`x`) points, normalized by the step size raised to the predictor order.
"""
function compute_local_error!(
        pred::Predictor,
        x_hat::FSVec{ComplexF64},
        x::FSVec{ComplexF64},
        norm::WeightedNorm,
        ds::Float64,
    )::Nothing
    if isnan(ds) || ds == 0.0
        pred.local_error = NaN
        return nothing
    end
    err = weighted_distance(x, x_hat, norm)
    pred.local_error = err / ds^pred.order
    return nothing
end

"""
    predict!(x_hat, pred, dt)

Compute the Pade (2,1) prediction for the next point along the path.
Falls back to quadratic Taylor when the Pade denominator is degenerate.
"""
function predict!(
        x_hat::FSVec{ComplexF64},
        pred::Predictor,
        dt::ComplexF64,
    )::Nothing
    if pred.method == PredictionMethod.HERMITE
        predict_hermite!(x_hat, pred, dt)
    else
        predict_pade21!(x_hat, pred, dt)
    end
    return nothing
end

function predict_pade21!(
        x_hat::FSVec{ComplexF64},
        pred::Predictor,
        dt::ComplexF64,
    )::Nothing
    n = length(x_hat)
    data = pred.tx3.data
    λ = pred.trust_region
    λ = isfinite(λ) && λ > 0 ? λ : 1.0
    λ2 = λ * λ
    λ3 = λ2 * λ
    tol = 1.0e-12
    tol2 = tol * tol

    @inbounds for i in 1:n
        x0 = data[1, i]
        x1 = data[2, i]
        x2 = data[3, i]
        x3 = data[4, i]

        c = fast_abs(x0)
        c1 = fast_abs(x1)
        c2 = fast_abs(x2)
        c3 = fast_abs(x3)
        τ = tol * sqrt(c * c + (c1 * λ)^2 + (c2 * λ2)^2 + (c3 * λ3)^2)

        if c3 * λ3 <= τ || c2 * λ2 <= τ
            x_hat[i] = x0 + dt * (x1 + dt * x2)
        else
            delta = 1 - dt * x3 / x2
            if abs2(delta) < tol2
                x_hat[i] = x0 + dt * (x1 + dt * x2)
            else
                x_hat[i] = x0 + dt * (x1 + dt * x2 / delta)
            end
        end
    end
    return nothing
end

# Cubic Hermite prediction in s-plane for singular paths (winding_number > 1).
# Converts t-plane Taylor data to s-plane (s = t^{1/m}) and interpolates.
function predict_hermite!(
        x_hat::FSVec{ComplexF64},
        pred::Predictor,
        dt::ComplexF64,
    )::Nothing
    m = pred.winding_number
    t = pred.t
    prev_t = pred.prev_t
    t_target = t + dt

    prev_s = t_to_s(prev_t, m)
    s = t_to_s(t, m)
    s_target = t_to_s(t_target, m)

    prev_μ = m > 2 ? m * prev_s^(m - 1) : (m == 2 ? 2 * prev_s : 1.0 + 0.0im)
    μ = m > 2 ? m * s^(m - 1) : (m == 2 ? 2 * s : 1.0 + 0.0im)

    cubic_hermite!(x_hat, pred.prev_tx1, prev_s, prev_μ, pred.tx3, s, μ, s_target)
    return nothing
end

# Cubic Hermite interpolation at `s_target` through the values `ty0[1, :]` at `s0`
# and `ty1[1, :]` at `s1`, with derivatives `μ0 * ty0[2, :]` and `μ1 * ty1[2, :]`.
function cubic_hermite!(
        x_hat::FSVec{ComplexF64},
        ty0::TaylorVector{N0, ComplexF64}, s0::S, μ0::M,
        ty1::TaylorVector{N1, ComplexF64}, s1::S, μ1::M,
        s_target::S,
    )::Nothing where {N0, N1, S <: Union{Float64, ComplexF64}, M <: Union{Float64, ComplexF64}}
    n = length(x_hat)
    u = (s_target - s0) / (s1 - s0)
    h00 = (1 + 2u) * (1 - u)^2
    h10 = (s_target - s0) * (1 - u)^2
    h01 = u^2 * (3 - 2u)
    h11 = (s_target - s0) * u * (u - 1)

    @inbounds for i in 1:n
        y0 = ty0.data[1, i]
        dy0 = μ0 * ty0.data[2, i]
        y1 = ty1.data[1, i]
        dy1 = μ1 * ty1.data[2, i]
        x_hat[i] = h00 * y0 + h10 * dy0 + h01 * y1 + h11 * dy1
    end
    return nothing
end

# Convert t to s-plane: s = t^{1/m} (positive real root for real positive t)
@inline function t_to_s(t::ComplexF64, m::Int)::ComplexF64
    r = fast_abs(t)
    if isreal(t) && real(t) > 0
        return complex(nthroot(r, m))
    else
        θ = mod(angle(t), 2π)
        return nthroot(r, m) * cis(θ / m)
    end
end
