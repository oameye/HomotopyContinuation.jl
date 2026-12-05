fast_abs(z::Complex) = sqrt(abs2(z))
fast_abs(x::Real) = abs(x)

const DEFAULT_REAL_TOL = 1.0e-6
const DEFAULT_CLUSTER_ATOL = 1.0e-14
const DEFAULT_CLUSTER_RTOL = 1.0e-8

"""
    LazyRef{T}

Single-slot cache for a value built on first use. `is_installed` reports whether
the slot holds a value, `install!` fills it, `Base.getindex` reads it.

Mutable because the slot is written after construction; the `@atomic` field is
what makes concurrent use safe. `T` may span several pointers, and the whole
slot is stored and loaded as one atomic unit, so a reader observes either an
empty slot or a complete value. `Base.RefValue{T}` cannot give that: for a
multi-field `T` its store writes one slot at a time while `isassigned` and its
load's null check both inspect only the first, so a reader can observe a value
whose remaining slots are still null.
"""
mutable struct LazyRef{T}
    @atomic value::T
    LazyRef{T}() where {T} = new{T}()
end

@inline is_installed(cache::LazyRef)::Bool = isdefined(cache, :value, :acquire)
@inline install!(cache::LazyRef{T}, value::T) where {T} =
    (@atomic :release cache.value = value; nothing)
@inline Base.getindex(cache::LazyRef{T}) where {T} = @atomic :acquire cache.value

@noinline invalid_option(name::Symbol, value, requirement::String) =
    throw(ArgumentError("`$name` must be $requirement, got $value."))

check_option(ok::Bool, name::Symbol, value, requirement::String)::Nothing =
    ok ? nothing : invalid_option(name, value, requirement)

random_gamma(rng::Random.AbstractRNG)::ComplexF64 = cis(2π * rand(rng))
random_gamma(seed::UInt32)::ComplexF64 = random_gamma(Random.MersenneTwister(seed))

# A second stream from the same seed: the seed vector differs from the one
# `MersenneTwister(seed)` builds, so the two never share draws.
tagged_rng(seed::UInt32, tag::UInt32)::Random.MersenneTwister =
    Random.MersenneTwister(UInt32[seed, tag])

nanmin(a, b) = isnan(a) ? b : (isnan(b) ? a : min(a, b))
nanmax(a, b) = isnan(a) ? b : (isnan(b) ? a : max(a, b))

# A stable sort owned by the package. Base's `sort!` compiles its algorithm
# selection for every comparator, a cost System construction would pay on first
# use for each of its orderings. Runs of `STABLE_SORT_RUN` elements are
# insertion-sorted, then merged bottom-up.
const STABLE_SORT_RUN = 32

function stable_sort!(values::Vector{T}, lt::F)::Vector{T} where {T, F}
    n = length(values)
    for lo in 1:STABLE_SORT_RUN:n
        insertion_sort!(values, lo, min(lo + STABLE_SORT_RUN - 1, n), lt)
    end
    n <= STABLE_SORT_RUN && return values
    src = values
    dst = similar(values)
    width = STABLE_SORT_RUN
    while width < n
        for lo in 1:(2 * width):n
            merge_runs!(dst, src, lo, min(lo + width - 1, n), min(lo + 2 * width - 1, n), lt)
        end
        src, dst = dst, src
        width *= 2
    end
    src === values || copyto!(values, src)
    return values
end

stable_sort_by!(values::Vector{T}, by::F) where {T, F} =
    stable_sort!(values, (a, b) -> isless(by(a), by(b)))

isgreater_than(a, b)::Bool = isless(b, a)

function stable_sortperm(keys::Vector{T}, lt::F)::Vector{Int} where {T, F}
    perm = collect(1:length(keys))
    stable_sort!(perm, (i, j) -> lt(keys[i], keys[j]))
    return perm
end

function insertion_sort!(values::Vector, lo::Int, hi::Int, lt::F)::Nothing where {F}
    for i in (lo + 1):hi
        value = values[i]
        j = i - 1
        while j >= lo && lt(value, values[j])
            values[j + 1] = values[j]
            j -= 1
        end
        values[j + 1] = value
    end
    return nothing
end

# Merge the sorted runs `src[lo:mid]` and `src[mid+1:hi]` into `dst[lo:hi]`, taking
# from the left run on ties.
function merge_runs!(
        dst::Vector{T}, src::Vector{T}, lo::Int, mid::Int, hi::Int, lt::F,
    )::Nothing where {T, F}
    i, j, k = lo, mid + 1, lo
    while i <= mid && j <= hi
        if lt(src[j], src[i])
            dst[k] = src[j]
            j += 1
        else
            dst[k] = src[i]
            i += 1
        end
        k += 1
    end
    while i <= mid
        dst[k] = src[i]
        i += 1
        k += 1
    end
    while j <= hi
        dst[k] = src[j]
        j += 1
        k += 1
    end
    return nothing
end

function nthroot(x::Real, N::Integer)
    return if N == 4
        sqrt(sqrt(x))
    elseif N == 2
        sqrt(x)
    elseif N == 3
        cbrt(x)
    elseif N == 1
        x
    elseif N == 0
        one(x)
    else
        x^(1 / N)
    end
end

# SegmentStepper: arc-length parametrization of a path segment from start to target.
# s ∈ [0, abs_Δ] is the current arc-length parameter.
# forward == true  → s increases from 0 to abs_Δ (abs(start) < abs(target))
# forward == false → s decreases from abs_Δ to 0
mutable struct SegmentStepper
    start::ComplexF64
    target::ComplexF64
    abs_Δ::Float64
    forward::Bool
    s::Float64
    s′::Float64
end

function SegmentStepper(start::ComplexF64, target::ComplexF64)
    abs_Δ = abs(target - start)
    forward = abs(start) < abs(target)
    s = forward ? 0.0 : abs_Δ
    return SegmentStepper(start, target, abs_Δ, forward, s, s)
end
SegmentStepper(start::Number, target::Number) =
    SegmentStepper(ComplexF64(start), ComplexF64(target))

function reinit!(S::SegmentStepper, start::ComplexF64, target::ComplexF64)::Nothing
    S.start = start
    S.target = target
    S.abs_Δ = abs(target - start)
    S.forward = abs(start) < abs(target)
    S.s = S.forward ? 0.0 : S.abs_Δ
    S.s′ = S.s
    return nothing
end
reinit!(S::SegmentStepper, start::Number, target::Number) =
    reinit!(S, ComplexF64(start), ComplexF64(target))

is_done(S::SegmentStepper)::Bool = S.forward ? S.s == S.abs_Δ : S.s == 0.0

step_success!(S::SegmentStepper) = (S.s = S.s′; S)

function propose_step!(S::SegmentStepper, Δs::Real)
    if S.forward
        S.s′ = min(S.s + Δs, S.abs_Δ)
    else
        S.s′ = max(S.s - Δs, 0.0)
    end
    return S
end

dist_to_target(S::SegmentStepper)::Float64 = S.forward ? S.abs_Δ - S.s : S.s

function t_helper(
        start::ComplexF64,
        target::ComplexF64,
        s::Float64,
        Δ::Float64,
        forward::Bool,
    )::ComplexF64
    return if forward
        if s == 0.0
            return start
        elseif s == Δ
            return target
        else
            return start + (s / Δ) * (target - start)
        end
    else
        if s == Δ
            return start
        elseif s == 0.0
            return target
        else
            return target + (s / Δ) * (start - target)
        end
    end
end

function Base.getproperty(S::SegmentStepper, sym::Symbol)
    if sym === :Δs
        s = getfield(S, :s)
        s′ = getfield(S, :s′)
        forward = getfield(S, :forward)
        return forward ? s′ - s : s - s′
    elseif sym === :t
        return t_helper(
            getfield(S, :start),
            getfield(S, :target),
            getfield(S, :s),
            getfield(S, :abs_Δ),
            getfield(S, :forward),
        )
    elseif sym === :t′
        return t_helper(
            getfield(S, :start),
            getfield(S, :target),
            getfield(S, :s′),
            getfield(S, :abs_Δ),
            getfield(S, :forward),
        )
    elseif sym === :Δt
        s = getfield(S, :s)
        s′ = getfield(S, :s′)
        abs_Δ = getfield(S, :abs_Δ)
        start = getfield(S, :start)
        target = getfield(S, :target)
        forward = getfield(S, :forward)
        return if forward
            ((s′ - s) / abs_Δ) * (target - start)
        else
            ((s - s′) / abs_Δ) * (target - start)
        end
    else
        return getfield(S, sym)
    end
end

function Base.show(io::IO, S::SegmentStepper)
    print(io, "SegmentStepper:")
    for field in (:start, :target, :t, :Δt)
        print(io, "\n • ", field, " → ", getproperty(S, field))
    end
    return
end

# `x` with the fields named in `updates` replaced, rebuilt through its default
# constructor. Field order is not part of the call, so a field added to the struct is
# carried over without a change in any caller.
with_fields(x::T, updates::NamedTuple) where {T} = T(
    ntuple(
        i -> get(updates, fieldname(T, i), getfield(x, i)), Val(fieldcount(T)),
    )...,
)
