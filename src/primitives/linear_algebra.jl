# MatrixWorkspace — efficient repeated solution of square or overdetermined
# linear systems Ax = b, with custom LU/QR factorizations.

const LA = LinearAlgebra

const QRFact = LA.QR{ComplexF64, Matrix{ComplexF64}, Vector{ComplexF64}}
const QRFactorizeFW = FunctionWrapper{Nothing, Tuple{QRFact}}
const QRSolveFW =
    FunctionWrapper{Nothing, Tuple{FSVec{ComplexF64}, QRFact, FSVec{ComplexF64}}}

# A square workspace never reaches the QR branch. Both entry points are erased
# behind a shape-chosen `FunctionWrapper`, and the tall pair is built through a
# dynamic call so a square-only session never compiles `qr!`.
unreachable_qr_factorize(::QRFact)::Nothing = nothing
unreachable_qr_solve(
    ::FSVec{ComplexF64}, ::QRFact, ::FSVec{ComplexF64},
)::Nothing = nothing

square_qr_ops()::Tuple{QRFactorizeFW, QRSolveFW} =
    (QRFactorizeFW(unreachable_qr_factorize), QRSolveFW(unreachable_qr_solve))
tall_qr_ops()::Tuple{QRFactorizeFW, QRSolveFW} =
    (QRFactorizeFW(qr!), QRSolveFW(qr_ldiv!))

"""
    MatrixWorkspace(m::Integer, n::Integer)

Workspace for repeatedly solving a square (`m == n`) or overdetermined (`m > n`)
complex linear system `Ax = b`. Set the entries with `WS[i, j] = aᵢⱼ` or
`copyto!(WS, A)`, call [`updated!`](@ref) after changing them, and solve with
`LinearAlgebra.ldiv!(x, WS, b)`, which factorizes on first use: LU for square
systems and least squares by QR otherwise. `LinearAlgebra.cond(WS)` estimates
the condition number in the infinity norm.
"""
mutable struct MatrixWorkspace <: AbstractMatrix{ComplexF64}
    const A::FSMat{ComplexF64}
    factorized::Bool
    lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}
    qr::QRFact
    const qr_factorize::QRFactorizeFW
    const qr_solve::QRSolveFW
    const qr_x::FSVec{ComplexF64}        # QR solution buffer
    const row_scaling::FSVec{Float64}
    scaled::Bool
    const x̄::FSVec{ComplexDF64}          # extended precision workspace
    const r::FSVec{ComplexF64}            # residual
    const r̄::FSVec{ComplexDF64}          # extended precision residual
    const δx::FSVec{ComplexF64}           # correction
    const inf_norm_est_work::FSVec{ComplexF64}
    const inf_norm_est_rwork::FSVec{Float64}
end

function MatrixWorkspace(m::Integer, n::Integer)::MatrixWorkspace
    A = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    return make_matrix_workspace(A, m, n)
end

function make_matrix_workspace(
        A::FSMat{ComplexF64}, m::Int, n::Int,
    )::MatrixWorkspace
    m >= n || throw(ArgumentError("Expected m >= n, got m=$m, n=$n"))

    row_scaling = FSVec{Float64}(ones(m))

    # LU: use copy of A for factors, ipiv as Vector{Int64}
    ipiv = zeros(Int64, m)
    lu = LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}(copy(A), ipiv, 0)

    # A plain Matrix, since `qr!` on an FSMat returns a QRCompactWY. The factors
    # copy `A` so `factorize!` is defined before the first `updated!`.
    qr_factors = m == n ? Matrix{ComplexF64}(undef, 0, 0) :
        copyto!(Matrix{ComplexF64}(undef, m, n), A)
    qr = LA.QR(qr_factors, Vector{ComplexF64}(undef, size(qr_factors, 2)))
    qr_x = FSVec{ComplexF64}(Vector{ComplexF64}(undef, m == n ? 0 : n))
    qr_factorize, qr_solve = m == n ? square_qr_ops() : tall_qr_ops()

    r = FSVec{ComplexF64}(zeros(ComplexF64, m))
    r̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, m))
    x̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, n))
    δx = FSVec{ComplexF64}(zeros(ComplexF64, n))
    inf_norm_est_work = FSVec{ComplexF64}(Vector{ComplexF64}(undef, n))
    inf_norm_est_rwork = FSVec{Float64}(Vector{Float64}(undef, n))

    return MatrixWorkspace(
        A, false, lu, qr, qr_factorize, qr_solve, qr_x, row_scaling, false,
        x̄, r, r̄, δx, inf_norm_est_work, inf_norm_est_rwork,
    )
end

# ---------------------------------------------------------------------------
# AbstractMatrix interface
# ---------------------------------------------------------------------------
Base.size(MW::MatrixWorkspace) = size(MW.A)

Base.@propagate_inbounds Base.getindex(MW::MatrixWorkspace, i::Integer) =
    getindex(MW.A, i)
Base.@propagate_inbounds Base.getindex(MW::MatrixWorkspace, i::Integer, j::Integer) =
    getindex(MW.A, i, j)
Base.@propagate_inbounds Base.setindex!(MW::MatrixWorkspace, x, i::Integer) =
    setindex!(MW.A, x, i)
Base.@propagate_inbounds Base.setindex!(MW::MatrixWorkspace, x, i::Integer, j::Integer) =
    setindex!(MW.A, x, i, j)
# Note: copyto! not overloaded for MatrixWorkspace to avoid SparseArrays ambiguities.

# ---------------------------------------------------------------------------
# updated! / factorize!
# ---------------------------------------------------------------------------

"""
    updated!(WS::MatrixWorkspace) -> WS

Mark the entries of `WS` as changed, so the next solve refactorizes.
"""
function updated!(MW::MatrixWorkspace)
    MW.factorized = false
    MW.scaled = false
    m, n = size(MW)
    if m == n
        @inbounds copyto!(MW.lu.factors, MW.A)
    else
        # Explicit element copy to avoid unaliascopy in Matrix←FSMat copyto!
        @inbounds for j in 1:n, i in 1:m
            MW.qr.factors[i, j] = MW.A[i, j]
        end
    end
    return MW
end

"""
    factorize!(WS::MatrixWorkspace) -> WS

Factorize `WS` in place: LU if it is square, QR if it is overdetermined. Does
nothing if `WS` is already factorized and unchanged since.
"""
function factorize!(WS::MatrixWorkspace)
    WS.factorized && return WS
    m, n = size(WS)
    if m == n
        lu!(WS.lu.factors, WS.lu.ipiv)
    else
        WS.qr_factorize(WS.qr)
    end
    WS.factorized = true
    return WS
end

# ---------------------------------------------------------------------------
# Custom LU factorization
# ---------------------------------------------------------------------------
# Adapted from LA.generic_lufact! with three changes:
# 1) abs2 instead of abs for pivot selection (avoids sqrt)
# 2) @fastmath naive division (no robust complex division needed)
# 3) Stores ipiv for row permutation

function lu!(A::AbstractMatrix{ComplexF64}, ipiv::Vector{Int64})
    m, n = size(A)
    minmn = min(m, n)
    @inbounds begin
        for k in 1:minmn
            # find pivot: index of max abs2 in column k, rows k:m
            kp = k
            amax = abs2(A[k, k])
            for i in (k + 1):m
                absi = abs2(A[i, k])
                kp, amax = ifelse(absi > amax, (i, absi), (kp, amax))
            end
            ipiv[k] = kp

            if !iszero(amax)
                # interchange rows k and kp
                if k != kp
                    for i in 1:n
                        tmp = A[k, i]
                        A[k, i] = A[kp, i]
                        A[kp, i] = tmp
                    end
                end
                # scale first column
                Akk = A[k, k]
                for i in (k + 1):m
                    @fastmath A[i, k] = A[i, k] / Akk
                end
            end
            # update the rest
            for j in (k + 1):n
                A_kj = A[k, j]
                for i in (k + 1):m
                    A[i, j] -= A[i, k] * A_kj
                end
            end
        end
    end
    return A
end

# ---------------------------------------------------------------------------
# Custom QR factorization
# ---------------------------------------------------------------------------
# Adapted from the LinearAlgebra implementation. The reflector divides by ξ1
# with `@fastmath` (~50% speedup), which forms |ξ1|² and is therefore only
# valid while that square is a normal float. After the update
# |ξ1| ∈ [‖x‖, 2‖x‖], so this holds for 1e-150 < ‖x‖ < 1e150. Other columns
# multiply by a reciprocal of ξ1 built from ξ1 / ‖x‖, whose modulus lies in
# [1, 2], as LAPACK's zlarfg scales by one reciprocal.

@inline function reflector!(x::AbstractVector{ComplexF64})
    n = length(x)
    @inbounds begin
        ξ1 = x[1]
        normu = euclidean_norm(x)
        if iszero(normu)
            return zero(ComplexF64)
        end
        ν = copysign(normu, real(ξ1))
        ξ1 += ν
        x[1] = -ν
        if 1.0e-150 < normu < 1.0e150
            for i in 2:n
                @fastmath x[i] = x[i] / ξ1
            end
        else
            w = ξ1 / normu
            ξ1⁻¹ = conj(w) / (abs2(w) * normu)
            for i in 2:n
                x[i] *= ξ1⁻¹
            end
        end
    end
    return ξ1 / ν
end

@inline function reflectorApply!(
        x::AbstractVector{ComplexF64}, τ::ComplexF64, A::StridedMatrix{ComplexF64},
    )
    m, n = size(A)
    @inbounds begin
        for j in 1:n
            # dot
            vAj = A[1, j]
            for i in 2:m
                vAj += x[i]' * A[i, j]
            end

            vAj = conj(τ) * vAj

            # ger
            A[1, j] -= vAj
            for i in 2:m
                A[i, j] -= x[i] * vAj
            end
        end
    end
    return A
end

function qr!(qr::LA.QR{ComplexF64})
    A = qr.factors
    τ = qr.τ
    m, n = size(A)
    for k in 1:min(m, n)
        x = view(A, k:m, k)
        τk = reflector!(x)
        τ[k] = τk
        reflectorApply!(x, τk, view(A, k:m, (k + 1):n))
    end
    return qr
end

# ---------------------------------------------------------------------------
# ldiv! helpers
# ---------------------------------------------------------------------------

@inline function forward_ipiv!(LU::LA.LU, b::AbstractVector)
    return apply_ipiv!(b, 1:length(LU.ipiv), LU.ipiv)
end

@inline function inverse_ipiv!(LU::LA.LU, b::AbstractVector)
    return apply_ipiv!(b, length(LU.ipiv):-1:1, LU.ipiv)
end

@inline function apply_ipiv!(b::AbstractVector, range::OrdinalRange, ipiv::Vector{Int64})
    @inbounds for i in range
        if i != ipiv[i]
            b[i], b[ipiv[i]] = b[ipiv[i]], b[i]
        end
    end
    return b
end

@inline function ldiv_upper!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = size(A, 2)
    @inbounds for j in n:-1:1
        xj = x[j] = (@fastmath A[j, j] \ b[j])
        for i in 1:(j - 1)
            b[i] -= A[i, j] * xj
        end
    end
    return b
end

@inline function ldiv_unit_lower!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = size(A, 2)
    @inbounds for j in 1:n
        xj = x[j] = b[j]
        for i in (j + 1):n
            b[i] -= A[i, j] * xj
        end
    end
    return x
end

function lu_ldiv!(
        x::AbstractVector{ComplexF64}, LU::LA.LU, b::AbstractVector{ComplexF64},
    )
    x === b || copyto!(x, b)
    forward_ipiv!(LU, x)
    ldiv_unit_lower!(LU.factors, x)
    ldiv_upper!(LU.factors, x)
    return x
end

# ---------------------------------------------------------------------------
# QR ldiv!
# ---------------------------------------------------------------------------

function lmul_Q_adj!(A::LA.QR{ComplexF64}, b::AbstractVector{ComplexF64})
    mA, nA = size(A.factors)
    mB = length(b)
    Afactors = A.factors
    @inbounds begin
        for k in 1:min(mA, nA)
            vBj = b[k]
            for i in (k + 1):mB
                vBj += conj(Afactors[i, k]) * b[i]
            end
            vBj = conj(A.τ[k]) * vBj
            b[k] -= vBj
            for i in (k + 1):mB
                b[i] -= Afactors[i, k] * vBj
            end
        end
    end
    return b
end

function qr_ldiv!(
        x::AbstractVector{ComplexF64}, QR::LA.QR{ComplexF64}, b::AbstractVector{ComplexF64},
    )
    # overwrites b; assumes QR is a tall matrix
    lmul_Q_adj!(QR, b)
    @inbounds for i in 1:length(x)
        x[i] = b[i]
    end
    ldiv_upper!(QR.factors, x)
    return x
end

# ---------------------------------------------------------------------------
# Main ldiv! dispatch
# ---------------------------------------------------------------------------

function LA.ldiv!(
        x::AbstractVector{ComplexF64}, WS::MatrixWorkspace, b::AbstractVector{ComplexF64},
    )
    m, n = size(WS)
    if (m, n) == (1, 1)
        @inbounds x[1] = b[1] / WS[1, 1]
        return x
    end
    WS.factorized || factorize!(WS)
    if m == n
        if WS.scaled
            @inbounds for i in eachindex(x, b)
                x[i] = WS.row_scaling[i] * b[i]
            end
            lu_ldiv!(x, WS.lu, x)
        else
            lu_ldiv!(x, WS.lu, b)
        end
    else
        copyto!(WS.r, b)
        WS.qr_solve(WS.qr_x, WS.qr, WS.r)
        @inbounds for i in eachindex(x, WS.qr_x)
            x[i] = WS.qr_x[i]
        end
    end
    return x
end

# ---------------------------------------------------------------------------
# Adjoint LU solve helpers (needed for condition number estimation)
# ---------------------------------------------------------------------------

@inline function ldiv_adj_unit_lower!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = size(A, 1)
    @inbounds for j in n:-1:1
        z = b[j]
        for i in n:-1:(j + 1)
            z -= conj(A[i, j]) * x[i]
        end
        x[j] = z
    end
    return x
end

@inline function ldiv_adj_upper!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = size(A, 1)
    @inbounds for j in 1:n
        z = b[j]
        for i in 1:(j - 1)
            z -= conj(A[i, j]) * x[i]
        end
        @fastmath x[j] = conj(A[j, j]) \ z
    end
    return x
end

function lu_ldiv_adj!(
        x::AbstractVector{ComplexF64}, LU::LA.LU, b::AbstractVector{ComplexF64},
    )
    x === b || copyto!(x, b)
    ldiv_adj_upper!(LU.factors, x)
    ldiv_adj_unit_lower!(LU.factors, x)
    inverse_ipiv!(LU, x)
    return x
end

# ---------------------------------------------------------------------------
# Skeel Row Scaling
# ---------------------------------------------------------------------------

"""
    skeel_row_scaling!(d, A, c, scaling_threshold = -30.0)

Compute optimal scaling factors `d` for the matrix `A` following Skeel (1979)
if `c` is approximately of the order of the solution of the linear system
of interest. The scaling factors are rounded to powers of 2.
A row whose weighted sum is more than `-scaling_threshold` binary orders below
the largest one is scaled by that bound rather than by its own sum, so a
near-zero row is never amplified. The result depends only on the ratios between
the row sums, not on the overall magnitude of `A`.
"""
function skeel_row_scaling!(
        d::AbstractVector{Float64},
        A::AbstractMatrix{ComplexF64},
        c::AbstractVector{Float64},
        scaling_threshold::Float64 = -30.0,
    )
    n = length(c)
    @inbounds d .= zero(Float64)
    @inbounds for j in 1:n
        cj = c[j]
        for i in 1:n
            d[i] += fast_abs(A[i, j]) * cj
        end
    end

    # Exponents on both sides: `maximum(d)` is a row sum, not a binary order.
    s = scaling_threshold + last(frexp(maximum(d)))
    @inbounds for i in 1:n
        d[i] = exp2(-max(Float64(last(frexp(d[i]))), s))
    end

    return d
end

"""
    skeel_row_scaling!(W::MatrixWorkspace, c)

Convenience wrapper: compute Skeel row scaling for `W.A` and store in `W.row_scaling`.
"""
function skeel_row_scaling!(W::MatrixWorkspace, c::AbstractVector{Float64})
    skeel_row_scaling!(W.row_scaling, W.A, c)
    return W
end

"""
    apply_row_scaling!(W::MatrixWorkspace)

Apply the computed row scaling to `W.lu.factors` and set `W.scaled = true`.
"""
function apply_row_scaling!(W::MatrixWorkspace)
    A, d = W.lu.factors, W.row_scaling
    m, n = size(A)
    @inbounds for j in 1:n, i in 1:m
        A[i, j] = A[i, j] * d[i]
    end
    W.scaled = true
    return W
end

# ---------------------------------------------------------------------------
# Residual Computation
# ---------------------------------------------------------------------------

# `r = Ax - b` in the precision of `r`: each entry of `A` and `b` is converted
# before it is used, so a double-double `r` and `x` give a double-double residual.
function residual!(
        r::AbstractVector{R},
        A::AbstractMatrix{S},
        x::AbstractVector{R},
        b::AbstractVector{S},
    ) where {R, S}
    m, n = size(A)
    r .= zero(R)
    @inbounds for j in 1:n
        xj = x[j]
        for i in 1:m
            r[i] += convert(R, A[i, j]) * xj
        end
    end
    @inbounds for i in 1:m
        r[i] -= convert(R, b[i])
    end
    return r
end

@inline function copy_df64!(
        dst::AbstractVector{ComplexDF64},
        src::AbstractVector{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(dst, src)
        dst[i] = ComplexDF64(src[i])
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Iterative Refinement
# ---------------------------------------------------------------------------

# One refinement step `x -= A \ (Ax - b)`, with the residual in double-double
# precision if `extended`. Returns the relative correction measured by `norm`.
function refinement_step!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::Union{WeightedNorm, InfNorm},
        extended::Bool,
    )::Float64
    if extended
        copy_df64!(M.x̄, x)
        residual!(M.r̄, M.A, M.x̄, b)
        @inbounds for i in eachindex(M.r, M.r̄)
            M.r[i] = M.r̄[i]
        end
    else
        residual!(M.r, M.A, x, b)
    end
    LA.ldiv!(M.δx, M, M.r)
    @inbounds for i in eachindex(x)
        x[i] -= M.δx[i]
    end
    return relative_correction(M.δx, x, norm)
end

@inline relative_correction(
    δx::AbstractVector{ComplexF64}, x::AbstractVector{ComplexF64}, norm::WeightedNorm,
)::Float64 = weighted_norm(δx, norm) / weighted_norm(x, norm)

@inline function relative_correction(
        δx::AbstractVector{ComplexF64}, x::AbstractVector{ComplexF64}, ::InfNorm,
    )::Float64
    norm_δx = 0.0
    norm_x = 0.0
    @inbounds for i in eachindex(x)
        norm_δx = max(norm_δx, fast_abs(δx[i]))
        norm_x = max(norm_x, fast_abs(x[i]))
    end
    return norm_x > 0 ? norm_δx / norm_x : norm_δx
end

# ---------------------------------------------------------------------------
# Multi-round Mixed-Precision Iterative Refinement
# ---------------------------------------------------------------------------

function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::Union{WeightedNorm, InfNorm},
        tol::Float64,
        max_iters::Int,
    )
    δ = refinement_step!(x, M, b, norm, true)
    δ < tol && return (accuracy = δ, diverged = false)
    for _ in 2:max_iters
        δ′ = refinement_step!(x, M, b, norm, true)
        if δ′ < tol
            return (accuracy = δ′, diverged = false)
        elseif δ′ > 0.5 * δ
            return (accuracy = δ′, diverged = true)
        end
        δ = δ′
    end
    return (accuracy = δ, diverged = false)
end

function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::WeightedNorm;
        tol::Float64 = sqrt(eps()),
        max_iters::Int = 3,
    )
    return iterative_refinement!(x, M, b, norm, tol, max_iters)
end

"""
    iterative_refinement!(x, WS::MatrixWorkspace, b; tol = sqrt(eps()), max_iters = 3)

Improve an approximate solution `x` of `WS * x = b` in place by mixed-precision
iterative refinement, with residuals computed in double-double precision. Stops
once the relative correction in the infinity norm is below `tol`, when it stops
decreasing, or after `max_iters` rounds, and returns `(accuracy, diverged)`: the
last relative correction and whether the refinement stopped because it grew.
"""
function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64};
        tol::Float64 = sqrt(eps()),
        max_iters::Int = 3,
    )
    return iterative_refinement!(x, M, b, InfNorm(), tol, max_iters)
end

# ---------------------------------------------------------------------------
# Condition Number Estimation (Higham 1988)
# ---------------------------------------------------------------------------

@inline function norm_inf_real(x::AbstractVector{Float64})::Float64
    isempty(x) && return 0.0
    @inbounds m = abs(x[1])
    @inbounds for i in 2:length(x)
        xi = abs(x[i])
        xi > m && (m = xi)
    end
    return m
end

"""
    inverse_inf_norm_est(WS::MatrixWorkspace)

Estimate the infinity norm of `A⁻¹` using Higham's 1-norm condition estimator (1988).
When `WS.scaled`, incorporates the row scaling.
"""
function inverse_inf_norm_est(WS::MatrixWorkspace)::Float64
    m, n = size(WS)
    m == n || return Inf
    WS.factorized || factorize!(WS)
    work = WS.inf_norm_est_work
    rwork = WS.inf_norm_est_rwork
    return if WS.scaled
        d = WS.row_scaling
        higham_inverse_inf_norm_est(
            WS.lu, work, rwork,
            (v, i) -> v * @inbounds(d[i]), (v, i) -> v / @inbounds(d[i]), unscaled,
        )
    else
        higham_inverse_inf_norm_est(WS.lu, work, rwork, unscaled, unscaled, unscaled)
    end
end

@inline unscaled(v, ::Int) = v
@inline unit_weight(::Int) = 1.0

# Higham (1988) estimate, a lower bound, of the infinity norm of a scaled inverse
# of the LU factorization `lu`. `adj_scale(v, i)` scales entry `i` after each
# solve with `lu'`, `fwd_scale(v, i)` before each solve with `lu`, and
# `col_unscale(v, i)` divides by the column scaling. The loop stops after one pass.
function higham_inverse_inf_norm_est(
        lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}},
        work::FSVec{ComplexF64},
        rwork::FSVec{Float64},
        adj_scale::FA,
        fwd_scale::FF,
        col_unscale::FC,
    )::Float64 where {FA, FF, FC}
    n = size(lu.factors, 1)
    y = work
    z = work
    ξ = work
    x = rwork

    @inbounds for i in 1:n
        x[i] = col_unscale(inv(n), i)
    end

    @inbounds for i in 1:n
        y[i] = x[i]
    end
    lu_ldiv_adj!(y, lu, y)

    @inbounds for i in 1:n
        y[i] = adj_scale(y[i], i)
    end

    γ = sum(fast_abs, y)

    @inbounds for i in 1:n
        ay = fast_abs(y[i])
        ξ[i] = iszero(ay) ? one(ComplexF64) : y[i] / ay
    end
    @inbounds for i in 1:n
        ξ[i] = fwd_scale(ξ[i], i)
    end

    lu_ldiv!(z, lu, ξ)

    @inbounds for i in 1:n
        x[i] = col_unscale(real(z[i]), i)
    end

    k = 2
    while true
        j = 1
        @inbounds max_xi = abs(x[1])
        @inbounds for i in 2:n
            abs_xi = abs(x[i])
            if abs_xi > max_xi
                j = i
                max_xi = abs_xi
            end
        end

        @inbounds for i in 1:n
            x[i] = zero(Float64)
        end
        @inbounds x[j] = col_unscale(one(Float64), j)

        @inbounds for i in 1:n
            y[i] = x[i]
        end
        lu_ldiv_adj!(y, lu, y)

        @inbounds for i in 1:n
            y[i] = adj_scale(y[i], i)
        end

        γ̄ = γ
        γ = sum(fast_abs, y)

        if γ ≤ γ̄
            γ = γ̄
            break
        end

        @inbounds for i in 1:n
            ay = fast_abs(y[i])
            ξ[i] = iszero(ay) ? one(ComplexF64) : y[i] / ay
        end
        @inbounds for i in 1:n
            ξ[i] = fwd_scale(ξ[i], i)
        end

        lu_ldiv!(z, lu, ξ)

        @inbounds for i in 1:n
            x[i] = col_unscale(real(z[i]), i)
        end

        k += 1
        if @inbounds(x[j] == norm_inf_real(x)) || k > 2
            break
        end
    end

    return nanmin(γ, Inf)
end

# The estimate for `(A D_c)⁻¹`, `D_c = diag(col_scaling)`. `factors_scaled` marks a
# factorization of `diag(lu_row_scaling) A` instead of `A`.
function scaled_inverse_inf_norm_est(
        lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}},
        col_scaling::FSVec{Float64},
        lu_row_scaling::FSVec{Float64},
        factors_scaled::Bool,
        work::FSVec{ComplexF64},
        rwork::FSVec{Float64},
    )::Float64
    row_unscale = (v, i) -> v * (factors_scaled ? @inbounds(lu_row_scaling[i]) : 1.0)
    return higham_inverse_inf_norm_est(
        lu, work, rwork, row_unscale, row_unscale, (v, i) -> v / @inbounds(col_scaling[i]),
    )
end

# Maximum absolute row sum of `A` with column `j` weighted by `col_weight(j)`. A
# NaN entry gives a NaN norm, since the IEEE `max` propagates it where
# `@fastmath max` may drop it.
function inf_norm_matrix(A::AbstractMatrix{ComplexF64}, col_weight::F)::Float64 where {F}
    m, n = size(A)
    norm_val = -Inf
    @inbounds for i in 1:m
        row_sum = 0.0
        for j in 1:n
            row_sum += fast_abs(A[i, j]) * col_weight(j)
        end
        norm_val = max(norm_val, row_sum)
    end
    return norm_val
end

"""
    LinearAlgebra.cond(WS::MatrixWorkspace)

Estimate the condition number of `WS` in the infinity norm. A NaN entry gives
NaN, as `LinearAlgebra.cond` does.
"""
function LA.cond(WS::MatrixWorkspace)
    m, n = size(WS)
    if m == n == 1
        a = WS.A[1, 1]
        isnan(a) && return NaN
        return iszero(a) ? Inf : 1.0
    end
    return inf_norm_matrix(WS.A, unit_weight) * inverse_inf_norm_est(WS)
end

# ---------------------------------------------------------------------------
# Jacobian wrapper
# ---------------------------------------------------------------------------

"""
    Jacobian

Wraps a `MatrixWorkspace` with factorization and solve counters.
Used by the Newton corrector and tracker to track solver statistics.
"""
struct Jacobian
    workspace::MatrixWorkspace
    factorizations::Base.RefValue{Int}
    ldivs::Base.RefValue{Int}
end

Jacobian(workspace::MatrixWorkspace) = Jacobian(workspace, Ref(0), Ref(0))

"""
    updated!(J::Jacobian)

Forward the `updated!` call to the underlying `MatrixWorkspace`.
"""
function updated!(J::Jacobian)
    updated!(J.workspace)
    return J
end

"""
    init!(J::Jacobian)

Reset the factorization and solve counters to zero.
"""
function init!(J::Jacobian)
    J.factorizations[] = 0
    J.ldivs[] = 0
    return J
end

Base.size(J::Jacobian) = size(J.workspace)

"""
    LA.ldiv!(x, J, b)

Solve `J x = b` using the underlying `MatrixWorkspace` and increment counters.
"""
function LA.ldiv!(
        x::AbstractVector{ComplexF64}, J::Jacobian, b::AbstractVector{ComplexF64},
    )
    J.factorizations[] += Int(!J.workspace.factorized)
    LA.ldiv!(x, J.workspace, b)
    J.ldivs[] += 1
    return x
end

"""
    LA.ldiv!(x, J, b, w)

Solve `J x = b` with automatic Skeel row scaling based on the weights of
`w::WeightedNorm`. For square systems, applies `skeel_row_scaling!` and
`apply_row_scaling!` before solving.
"""
function LA.ldiv!(
        x::AbstractVector{ComplexF64},
        J::Jacobian,
        b::AbstractVector{ComplexF64},
        w::WeightedNorm,
    )
    m, n = size(J.workspace)
    if m == n && !J.workspace.factorized
        skeel_row_scaling!(J.workspace, w.weights)
        apply_row_scaling!(J.workspace)
    end
    return LA.ldiv!(x, J, b)
end

"""
    LA.cond(J::Jacobian)

Delegate condition number estimation to the underlying `MatrixWorkspace`.
"""
LA.cond(J::Jacobian) = LA.cond(J.workspace)
