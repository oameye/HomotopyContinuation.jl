# Norms: InfNorm, EuclideanNorm and WeightedNorm for homotopy continuation.
# Only the infinity norm is used internally. WeightedNorm is hardcoded to infinity norm.
# Weights are stored in FSVec{Float64} for a single concrete type regardless of size.

"""
    InfNorm()

The infinity norm ``\\max_i |x_i|``, as a value that can be passed wherever a
`distance` is taken (`UniquePoints`, `multiplicities`, `unique_points`,
`monodromy`). This is the default everywhere.
"""
struct InfNorm end

"""
    EuclideanNorm()

The Euclidean norm ``\\sqrt{\\sum_i |x_i|^2}``, as a value that can be passed
wherever a `distance` is taken (`UniquePoints`, `multiplicities`,
`unique_points`, `monodromy`).
"""
struct EuclideanNorm end

# Squared moduli overflow above about 1.3e154 and lose precision below about
# 1.5e-154. A sum of squares outside [floatmin, Inf) therefore triggers a second
# pass that divides by the largest modulus first, as `LinearAlgebra.norm` does.
# NaN fails both comparisons and propagates from the first pass.
@inline sumsq_out_of_range(s::Real) = s < floatmin(s) || isinf(s)

# The norms and distances reduce the moduli of `entry(i)`, such as `x[i] - y[i]`
# or `x[i] / wᵢ`, recomputing it on a second pass instead of storing it.
@inline function euclidean_reduction(entry::F, indices, ::Type{T}) where {F, T}
    s = zero(T)
    @inbounds @simd for i in indices
        s += abs2(entry(i))
    end
    sumsq_out_of_range(s) && return scaled_euclidean_reduction(entry, indices, T)
    return sqrt(s)
end

@noinline function scaled_euclidean_reduction(entry::F, indices, ::Type{T}) where {F, T}
    m = zero(T)
    @inbounds for i in indices
        m = max(m, abs(entry(i)))
    end
    (iszero(m) || !isfinite(m)) && return m
    s = zero(m)
    @inbounds for i in indices
        s += abs2(entry(i) / m)
    end
    return m * sqrt(s)
end

"""
    euclidean_norm(x::AbstractVector)

Compute the Euclidean norm ``\\sqrt{\\sum_i |x_i|^2}`` without overflow or
underflow in the squared moduli.
"""
@inline euclidean_norm(x::AbstractVector) =
    euclidean_reduction(i -> @inbounds(x[i]), eachindex(x), float(real(eltype(x))))

"""
    euclidean_distance(x::AbstractVector, y::AbstractVector)

Compute the Euclidean distance ``\\sqrt{\\sum_i |x_i - y_i|^2}`` without
overflow or underflow in the squared moduli.
"""
@inline euclidean_distance(x::AbstractVector, y::AbstractVector) = euclidean_reduction(
    i -> @inbounds(x[i] - y[i]), eachindex(x, y),
    float(real(promote_type(eltype(x), eltype(y)))),
)

Base.@kwdef struct WeightedNormOptions
    scale_min::Float64 = 1.0e-4
    scale_abs_min::Float64 = 1.0e-6
    scale_max::Float64 = exp2(511)
end

"""
    WeightedNorm(weights, options)

A weighted infinity norm ``||D⁻¹x||_∞`` where ``D`` is the diagonal matrix with
diagonal `weights`. Weights are updated dynamically via `init!` and `update!`
so that ``||D⁻¹x||_∞ ≈ 1``.
"""
struct WeightedNorm
    weights::FSVec{Float64}
    options::WeightedNormOptions
end

WeightedNorm(weights::FSVec{Float64}) = WeightedNorm(weights, WeightedNormOptions())
WeightedNorm(n::Integer) = WeightedNorm(FSVec{Float64}(ones(n)), WeightedNormOptions())

Base.length(w::WeightedNorm) = length(w.weights)

# `abs2` avoids a square root per entry; the `abs` pass runs only when the largest
# squared modulus overflows or underflows. The IEEE `max` returns NaN once any
# operand is NaN, so a NaN entry gives a NaN norm; `@fastmath max` would drop it.
@inline function inf_reduction(entry::F, n::Int, ::Type{T}) where {F, T}
    n == 0 && return zero(T)
    dmax = abs2(entry(1))
    for i in 2:n
        dmax = max(dmax, abs2(entry(i)))
    end
    if sumsq_out_of_range(dmax)
        dmax = abs(entry(1))
        for i in 2:n
            dmax = max(dmax, abs(entry(i)))
        end
        return dmax
    end
    return sqrt(dmax)
end

@noinline throw_length_mismatch(n::Integer, m::Integer) =
    throw(DimensionMismatch("expected length $n, got length $m"))

"""
    inf_norm(x::AbstractVector)

Compute the infinity norm ``\\max_i |x_i|``.
Uses `abs2` for speed; falls back to `abs` when the largest squared modulus
overflows or underflows.
"""
@inline function inf_norm(x::AbstractVector)
    Base.require_one_based_indexing(x)
    return inf_reduction(i -> @inbounds(x[i]), length(x), float(real(eltype(x))))
end

"""
    inf_distance(x::AbstractVector, y::AbstractVector)

Compute the infinity-norm distance ``\\max_i |x_i - y_i|``.
"""
@inline function inf_distance(x::AbstractVector, y::AbstractVector)
    Base.require_one_based_indexing(x, y)
    n = length(x)
    length(y) == n || throw_length_mismatch(n, length(y))
    return inf_reduction(
        i -> @inbounds(x[i] - y[i]), n, float(real(promote_type(eltype(x), eltype(y)))),
    )
end

"""
    weighted_norm(x::AbstractVector, w::WeightedNorm)

Compute ``||D^{-1}x||_\\infty = \\max_i |x_i / w_i|``.
"""
@inline function weighted_norm(x::AbstractVector, w::WeightedNorm)
    Base.require_one_based_indexing(x)
    n = length(x)
    weights = w.weights
    length(weights) == n || throw_length_mismatch(n, length(weights))
    return inf_reduction(
        i -> @inbounds(x[i] / weights[i]), n, float(real(eltype(x))),
    )
end

"""
    weighted_distance(x::AbstractVector, y::AbstractVector, w::WeightedNorm)

Compute ``||D^{-1}(x-y)||_\\infty = \\max_i |(x_i - y_i) / w_i|``.
"""
@inline function weighted_distance(
        x::AbstractVector,
        y::AbstractVector,
        w::WeightedNorm,
    )
    Base.require_one_based_indexing(x, y)
    n = length(x)
    weights = w.weights
    length(y) == n || throw_length_mismatch(n, length(y))
    length(weights) == n || throw_length_mismatch(n, length(weights))
    return inf_reduction(
        i -> @inbounds((x[i] - y[i]) / weights[i]), n,
        float(real(promote_type(eltype(x), eltype(y)))),
    )
end

# ---------------------------------------------------------------------------
# init!: set weights from x so that ||D⁻¹x||_∞ ≈ 1
# ---------------------------------------------------------------------------

"""
    init!(w::WeightedNorm, x::AbstractVector)

Initialize the weights of `w` from `x` so that ``||D^{-1}x||_\\infty \\approx 1``.
"""
function init!(w::WeightedNorm, x::AbstractVector)
    opts = w.options
    point_norm = inf_norm(x)
    weights = w.weights
    for i in eachindex(x)
        @inbounds wᵢ = fast_abs(x[i])
        if wᵢ < opts.scale_min * point_norm
            wᵢ = opts.scale_min * point_norm
        elseif wᵢ > opts.scale_max * point_norm
            wᵢ = opts.scale_max * point_norm
        end
        @inbounds weights[i] = max(wᵢ, opts.scale_abs_min)
    end
    return w
end

# ---------------------------------------------------------------------------
# update!: interpolate weights toward new x
# ---------------------------------------------------------------------------

"""
    update!(w::WeightedNorm, x::AbstractVector)

Update the weights of `w` by interpolating between the previous weights and
the elementwise magnitudes of `x`.
"""
function update!(w::WeightedNorm, x::AbstractVector)
    opts = w.options
    norm_x = weighted_norm(x, w)
    weights = w.weights
    for i in eachindex(x)
        @inbounds wᵢ = (fast_abs(x[i]) + weights[i]) / 2
        if wᵢ < opts.scale_min * norm_x
            wᵢ = opts.scale_min * norm_x
        elseif wᵢ > opts.scale_max * norm_x
            wᵢ = opts.scale_max * norm_x
        end
        if isfinite(wᵢ)
            @inbounds weights[i] = max(wᵢ, opts.scale_abs_min)
        end
    end
    return w
end
