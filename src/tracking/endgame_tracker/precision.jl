# A Jacobian that is exactly singular at the endpoint still has a double-precision
# condition number near 1/eps, because the endpoint is rounded; a regular root keeps
# its condition number whatever the precision. Above this bound the endgame refines
# the endpoint in double-double precision and measures the condition number there,
# where the two separate by about sixteen orders of magnitude.
const HIGH_PRECISION_COND = 1.0e8

struct PrecisionBuffers
    x::FSVec{ComplexDF64}
    y::FSVec{ComplexDF64}
    u::FSVec{ComplexDF64}
    r::FSVec{ComplexF64}
    δ::FSVec{ComplexF64}
    J::FSMat{ComplexDF64}
    col::FSVec{ComplexDF64}
    row_sums::FSVec{Float64}
    piv::Vector{Int}
end

PrecisionBuffers(m::Int, n::Int) = PrecisionBuffers(
    FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
    FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
    FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
    FSVec{ComplexF64}(zeros(ComplexF64, m)),
    FSVec{ComplexF64}(zeros(ComplexF64, n)),
    FSMat{ComplexDF64}(zeros(ComplexDF64, m, n)),
    FSVec{ComplexDF64}(zeros(ComplexDF64, max(m, n))),
    FSVec{Float64}(zeros(max(m, n))),
    zeros(Int, n),
)

# Refinement has converged when it cut the residual by `RESIDUAL_REDUCTION`, from
# double-precision rounding to the double-double level, or when the residual relative
# to the size of the terms reached `REFINED_RESIDUAL`. The point then lies on the
# solution set to that accuracy, whatever the condition number there.
const RESIDUAL_REDUCTION = 1.0e-12
const REFINED_RESIDUAL = 1.0e-28

# Newton on `H(x, 0)` with the residual in double-double and the factorization `ws` at
# the double-precision endpoint. A step that does not halve the residual ends it, since
# then the double-precision factorization cannot refine the point.
function refine_in_double_double!(
        B::PrecisionBuffers, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        ws::MatrixWorkspace, col_scaling::FSVec{Float64},
    )::Bool
    @inbounds for i in eachindex(x)
        B.x[i] = ComplexDF64(x[i])
    end
    evaluate!(B.r, H, B.x, complex(0.0))
    initial = maximum(abs, B.r)
    previous = initial
    for _ in 1:10
        LA.ldiv!(B.δ, ws, B.r)
        all(isfinite, B.δ) || return false
        @inbounds for i in eachindex(B.x)
            B.x[i] -= B.δ[i]
        end
        evaluate!(B.r, H, B.x, complex(0.0))
        current = maximum(abs, B.r)
        current <= RESIDUAL_REDUCTION * initial && return true
        max_relative_residual(B.r, ws.A, col_scaling) <= REFINED_RESIDUAL && return true
        current < previous / 2 || return false
        previous = current
    end
    return false
end

# Column `j` of the Jacobian at `B.x`, times `scale`, from the fourth-order central
# difference of the double-double residual.
function jacobian_column!(
        B::PrecisionBuffers, H::HomotopyEvaluator, j::Int, scale::Float64,
    )::Nothing
    xj = B.x[j]
    h = 1.0e-8 * max(1.0, abs(ComplexF64(xj)))
    @inbounds for (step, weight) in ((h, 8.0), (-h, -8.0), (2h, -1.0), (-2h, 1.0))
        B.y[j] = xj + step
        evaluate!(B.u, H, B.y, complex(0.0))
        for i in eachindex(B.u)
            B.J[i, j] += weight * B.u[i]
        end
    end
    B.y[j] = xj
    c = scale / (12h)
    @inbounds for i in axes(B.J, 1)
        B.J[i, j] *= c
    end
    return nothing
end

# The condition number `scaled_cond` measures, at the endpoint refined in double-double.
# An endpoint that refinement does not converge to is not a regular root.
function high_precision_cond!(
        B::PrecisionBuffers, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        ws::MatrixWorkspace, col_scaling::FSVec{Float64},
    )::Float64
    refine_in_double_double!(B, H, x, ws, col_scaling) || return Inf
    m, n = size(B.J)
    @inbounds for j in 1:n
        B.y[j] = B.x[j]
    end
    fill!(B.J, zero(ComplexDF64))
    for j in 1:n
        jacobian_column!(B, H, j, col_scaling[j])
    end
    κ = if m == n == 1
        inv(dd_abs(B.J[1, 1]))
    elseif m == n
        lu_inf_cond!(B)
    else
        qr_diagonal_cond!(B)
    end
    return isnan(κ) ? Inf : κ
end

dd_abs(z::ComplexDF64)::Float64 = abs(ComplexF64(z))

# ‖J‖∞ ‖J⁻¹‖∞ with the inverse formed column by column from an LU with partial pivoting.
function lu_inf_cond!(B::PrecisionBuffers)::Float64
    J, n = B.J, size(B.J, 1)
    norm_J = 0.0
    @inbounds for i in 1:n
        s = 0.0
        for j in 1:n
            s += dd_abs(J[i, j])
        end
        norm_J = max(norm_J, s)
    end
    @inbounds for k in 1:n
        p = k
        for i in (k + 1):n
            dd_abs(J[i, k]) > dd_abs(J[p, k]) && (p = i)
        end
        B.piv[k] = p
        if p != k
            for j in 1:n
                J[k, j], J[p, j] = J[p, j], J[k, j]
            end
        end
        iszero(J[k, k]) && return Inf
        d = inv(J[k, k])
        for i in (k + 1):n
            J[i, k] *= d
            for j in (k + 1):n
                J[i, j] -= J[i, k] * J[k, j]
            end
        end
    end
    fill!(B.row_sums, 0.0)
    @inbounds for k in 1:n
        fill!(B.col, zero(ComplexDF64))
        B.col[k] = one(ComplexDF64)
        for i in 1:n
            p = B.piv[i]
            B.col[i], B.col[p] = B.col[p], B.col[i]
        end
        for i in 1:n, j in 1:(i - 1)
            B.col[i] -= J[i, j] * B.col[j]
        end
        for i in n:-1:1
            for j in (i + 1):n
                B.col[i] -= J[i, j] * B.col[j]
            end
            B.col[i] /= J[i, i]
        end
        for i in 1:n
            B.row_sums[i] += dd_abs(B.col[i])
        end
    end
    norm_inv = 0.0
    @inbounds for i in 1:n
        norm_inv = max(norm_inv, B.row_sums[i])
    end
    return norm_J * norm_inv
end

# The spread of the diagonal of R from a Householder QR, as `scaled_cond` measures an
# overdetermined Jacobian.
function qr_diagonal_cond!(B::PrecisionBuffers)::Float64
    J = B.J
    m, n = size(J)
    rmax, rmin = 0.0, Inf
    @inbounds for k in 1:n
        α = zero(DoubleF64)
        for i in k:m
            α += abs2(J[i, k])
        end
        α = sqrt(α)
        rkk = Float64(α)
        rmax = max(rmax, rkk)
        rmin = min(rmin, rkk)
        iszero(rkk) && return Inf
        phase = iszero(J[k, k]) ? one(ComplexDF64) : J[k, k] / sqrt(abs2(J[k, k]))
        for i in k:m
            B.col[i] = J[i, k]
        end
        B.col[k] += phase * α
        vnorm2 = zero(DoubleF64)
        for i in k:m
            vnorm2 += abs2(B.col[i])
        end
        for j in (k + 1):n
            s = zero(ComplexDF64)
            for i in k:m
                s += conj(B.col[i]) * J[i, j]
            end
            s = (s + s) / vnorm2
            for i in k:m
                J[i, j] -= s * B.col[i]
            end
        end
    end
    return rmax / rmin
end
