# `A` is stored transposed so the inner loop runs over the contiguous index.
struct SlicedSystem <: AbstractSystem
    system::SystemEvaluator
    Aᵗ::FSMat{ComplexF64}
    b::FSVec{ComplexF64}
    # empty unless the problem is projective
    chart::Vector{ComplexF64}
end

function SlicedSystem(
        system::SystemEvaluator, L::LinearSubspace,
        chart::Vector{ComplexF64} = ComplexF64[],
    )::SlicedSystem
    E = extrinsic(convert(LinearSubspace{ComplexF64}, L))
    n = size(system)[2]
    size(E.A, 2) == n || throw(
        ArgumentError(
            "The subspace lives in dimension $(size(E.A, 2)), but the system has " *
                "$n variables.",
        ),
    )
    isempty(chart) || length(chart) == n || throw(
        ArgumentError("The chart must have length $n, got $(length(chart))."),
    )
    return SlicedSystem(
        system,
        FSMat{ComplexF64}(collect(transpose(E.A))),
        FSVec{ComplexF64}(copy(E.b)),
        chart,
    )
end

sliced_evaluator(
    inner::SystemEvaluator, L::LinearSubspace, chart::Vector{ComplexF64},
)::SystemEvaluator = SystemEvaluator(SlicedSystem(inner, L, chart))

clone_system(S::SlicedSystem)::SlicedSystem = SlicedSystem(
    clone_system_evaluator(S.system), copy(S.Aᵗ), copy(S.b), copy(S.chart),
)

nlinear(S::SlicedSystem)::Int = size(S.Aᵗ, 2)

function Base.size(S::SlicedSystem)::Tuple{Int, Int}
    m, n = size(S.system)
    return (m + nlinear(S) + (isempty(S.chart) ? 0 : 1), n)
end

nparameters(S::SlicedSystem)::Int = nparameters(S.system)

# The accumulator follows the input precision; only the store rounds.
@inline function sliced_rows!(
        u::FSVec{U}, S::SlicedSystem, x::FSVec{X}, m::Int,
    )::Nothing where {U <: Complex, X <: Complex}
    k = nlinear(S)
    n = size(S.Aᵗ, 1)
    @inbounds for i in 1:k
        acc = -X(S.b[i])
        for j in 1:n
            acc = muladd(S.Aᵗ[j, i], x[j], acc)
        end
        u[m + i] = U(acc)
    end
    isempty(S.chart) || (u[m + k + 1] = U(evaluate_chart(S.chart, x)))
    return nothing
end

function evaluate!(
        u::FSVec{T}, S::SlicedSystem,
        x::FSVec{X}, p::FSVec{ComplexF64},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, X <: Union{T, ComplexDF64}}
    evaluate!(u, S.system, x, p)
    sliced_rows!(u, S, x, size(S.system)[1])
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::SlicedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate_and_jacobian!(u, U, S.system, x, p)
    m = size(S.system)[1]
    sliced_rows!(u, S, x, m)
    k = nlinear(S)
    n = size(S.Aᵗ, 1)
    @inbounds for j in 1:n, i in 1:k
        U[m + i, j] = S.Aᵗ[j, i]
    end
    if !isempty(S.chart)
        @inbounds for j in 1:n
            U[m + k + 1, j] = S.chart[j]
        end
    end
    return nothing
end

# The order-K coefficient of `A x(t) − b` is `A x_K`, not zero: a straight-line
# homotopy asks for the order-(K-1) coefficient with a nonzero top row, and
# dropping the term there costs prediction accuracy.
@inline function sliced_taylor_rows!(
        u::FSVec{ComplexF64}, S::SlicedSystem, tx::TaylorVector{N, ComplexF64},
        ::Val{K},
    )::Nothing where {N, K}
    x_K = vectors(tx)[K + 1]
    m = size(S.system)[1]
    k = nlinear(S)
    n = size(S.Aᵗ, 1)
    @inbounds for i in 1:k
        acc = zero(ComplexF64)
        for j in 1:n
            acc = muladd(S.Aᵗ[j, i], x_K[j], acc)
        end
        u[m + i] = acc
    end
    isempty(S.chart) || (u[m + k + 1] = chart_taylor_row(S.chart, tx, Val(K)))
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, S::SlicedSystem,
        tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    taylor!(u, v, S.system, tx, p)
    sliced_taylor_rows!(u, S, tx, v)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, S::SlicedSystem,
        tx::TaylorVector{N, ComplexF64}, tp::TaylorVector{M, ComplexF64},
    )::Nothing where {K, N, M}
    taylor!(u, v, S.system, tx, tp)
    sliced_taylor_rows!(u, S, tx, v)
    return nothing
end
