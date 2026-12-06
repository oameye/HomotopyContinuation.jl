"""
    AffineChartHomotopy(H::AbstractHomotopy, chart::Vector{ComplexF64})

The homotopy `[H(x, t); chart'x - 1]` for a homotopy `H(x, t)` homogeneous in
`x`: it tracks the representatives of projective points on the affine chart
`{x | chart'x = 1}`, appending that equation as a last row. `chart` has one
entry per variable of `H`; [`on_affine_chart`](@ref) draws a random one.
[`solve`](@ref) rescales start points onto the chart.
"""
struct AffineChartHomotopy{H <: AbstractHomotopy} <: AbstractHomotopy
    homotopy::H
    chart::Vector{ComplexF64}
end

Base.size(H::AffineChartHomotopy) = (size(H.homotopy)[1] + 1, size(H.homotopy)[2])

clone_homotopy(H::AffineChartHomotopy)::AffineChartHomotopy =
    AffineChartHomotopy(clone_homotopy(H.homotopy), copy(H.chart))

"""
    on_affine_chart(F::System)
    on_affine_chart(H::AbstractHomotopy[, chart])

Construct an `AffineChartSystem` (resp. `AffineChartHomotopy`) on a randomly
generated chart `v`. Each entry is drawn independently from a normal
distribution.
"""
on_affine_chart(F::System) =
    AffineChartSystem(clone_system_evaluator(F), randn(ComplexF64, nvariables(F)))
on_affine_chart(
    H::AbstractHomotopy,
    chart::Vector{ComplexF64} = randn(ComplexF64, size(H)[2]),
) = AffineChartHomotopy(H, chart)

function on_chart!(x::AbstractVector{ComplexF64}, H::AffineChartHomotopy)::Nothing
    on_chart!(x, H.chart)
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, H::AffineChartHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate!(u, H.homotopy, x, t)
    u[size(H.homotopy)[1] + 1] = evaluate_chart(H.chart, x)
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, H::AffineChartHomotopy,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    evaluate!(u, H.homotopy, x, t)
    u[size(H.homotopy)[1] + 1] = ComplexF64(evaluate_chart(H.chart, x))
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::AffineChartHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    # The wrapped homotopy writes only its own rows; the chart row follows.
    evaluate_and_jacobian!(u, U, H.homotopy, x, t)
    m = size(H.homotopy)[1]
    u[m + 1] = evaluate_chart(H.chart, x)
    n = size(H.homotopy)[2]
    @inbounds for j in 1:n
        U[m + 1, j] = H.chart[j]
    end
    return nothing
end

# Zero here: a homotopy is the outermost wrapper and the predictor zeroes the
# highest-order row of `tx` before each call.
function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::AffineChartHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    taylor!(u, Val(1), H.homotopy, x, t)
    u[size(H.homotopy)[1] + 1] = zero(ComplexF64)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, H::AffineChartHomotopy,
        tx::TaylorVector{N, ComplexF64}, t::ComplexF64,
    )::Nothing where {K, N}
    taylor!(u, v, H.homotopy, tx, t)
    u[size(H.homotopy)[1] + 1] = zero(ComplexF64)
    return nothing
end

# Without these passthroughs retargeting falls through to the `AbstractHomotopy` no-op
# and leaves the inner homotopy on stale subspaces.
set_subspaces!(
    H::AffineChartHomotopy{<:SubspaceHomotopy},
    start::LinearSubspace, target::LinearSubspace,
)::Nothing = set_subspaces!(H.homotopy, start, target)
start_parameters!(
    H::AffineChartHomotopy{<:SubspaceHomotopy}, p::LinearSubspace,
)::Nothing = start_parameters!(H.homotopy, p)
target_parameters!(
    H::AffineChartHomotopy{<:SubspaceHomotopy}, q::LinearSubspace,
)::Nothing = target_parameters!(H.homotopy, q)

set_parameters!(
    H::AffineChartHomotopy{ParameterHomotopy},
    p::AbstractVector{<:Number}, q::AbstractVector{<:Number},
)::Nothing = set_parameters!(H.homotopy, p, q)
start_parameters!(
    H::AffineChartHomotopy{ParameterHomotopy}, p::AbstractVector{<:Number},
)::Nothing = start_parameters!(H.homotopy, p)
target_parameters!(
    H::AffineChartHomotopy{ParameterHomotopy}, q::AbstractVector{<:Number},
)::Nothing = target_parameters!(H.homotopy, q)

"""
    with_linear_subspace_homotopy(f, F::System, V::LinearSubspace, W::LinearSubspace;
                                  coords = SubspaceCoords.AUTO,
                                  gamma)

Run `f` on the homotopy that moves `V` to `W`: an
[`IntrinsicSubspaceHomotopy`](@ref) for `coords = SubspaceCoords.INTRINSIC` or an
[`ExtrinsicSubspaceHomotopy`](@ref) for `coords = SubspaceCoords.EXTRINSIC`.
`SubspaceCoords.AUTO` picks intrinsic coordinates when `dim(V) <= codim(V)`. The
complex number `gamma` is the γ-trick constant of the homotopy, by default the
fixed one of [`IntrinsicSubspaceHomotopy`](@ref). For a homogeneous
system with linear subspaces the problem is put on a random affine chart: the
intrinsic route appends the chart row to the system, the extrinsic route wraps
the homotopy in an [`AffineChartHomotopy`](@ref), which is what makes
[`solve`](@ref) place the start points on that chart.

The homotopy is handed to `f` rather than returned, so that `f` receives it as
the concrete type the branch built.

```julia
with_linear_subspace_homotopy(F, V, W) do H
    solve(H, starts)
end
```
"""
function with_linear_subspace_homotopy(
        f::Fn,
        F::System,
        V::LinearSubspace,
        W::LinearSubspace;
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        gamma::Number = DEFAULT_GAMMA,
    ) where {Fn}
    projective = is_linear(V) && is_linear(W) && is_homogeneous(F)
    if use_intrinsic(coords, V)
        return projective ?
            f(
                IntrinsicSubspaceHomotopy(
                    SystemEvaluator(on_affine_chart(F)), V, W; gamma = gamma,
                ),
            ) :
            f(IntrinsicSubspaceHomotopy(clone_system_evaluator(F), V, W; gamma = gamma))
    end
    H = ExtrinsicSubspaceHomotopy(clone_system_evaluator(F), V, W; gamma = gamma)
    return projective ? f(on_affine_chart(H)) : f(H)
end
