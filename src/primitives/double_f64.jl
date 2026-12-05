# DoubleF64: extended-precision arithmetic using error-free transformations.
# The transcendental surface is limited to what the tape can execute: `exp`,
# `log`, `sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`
# and `tanh`.

# ---------------------------------------------------------------------------
# Error-free transformations
# ---------------------------------------------------------------------------

"""
    quick_two_sum(a, b)

Computes `s = fl(a+b)` and `e = err(a+b)`. Assumes `|a| ≥ |b|`.
"""
@inline function quick_two_sum(a::Float64, b::Float64)
    s = a + b
    e = b - (s - a)
    return s, e
end

"""
    two_sum(a, b)

Computes `s = fl(a+b)` and `e = err(a+b)`.
"""
@inline function two_sum(a::Float64, b::Float64)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e
end

"""
    two_diff(a, b)

Computes `s = fl(a-b)` and `e = err(a-b)`.
"""
@inline function two_diff(a::Float64, b::Float64)
    s = a - b
    v = s - a
    e = (a - (s - v)) - (b + v)
    return s, e
end

"""
    two_prod(a, b)

Computes `s = fl(a*b)` and `e = err(a*b)`.
"""
@inline function two_prod(a::Float64, b::Float64)
    p = a * b
    e = fma(a, b, -p)
    return p, e
end

"""
    two_square(a)

Computes `s = fl(a*a)` and `e = err(a*a)`. Faster than [`two_prod(a, a)`](@ref).
"""
@inline function two_square(a::Float64)
    p = a * a
    e = fma(a, a, -p)
    return p, e
end

# ---------------------------------------------------------------------------
# DoubleF64 type
# ---------------------------------------------------------------------------

"""
    DoubleF64 <: AbstractFloat

Double-precision floating-point number represented as the unevaluated sum of
two `Float64` values (`hi` and `lo`), giving approximately 31 decimal digits
of precision.
"""
struct DoubleF64 <: AbstractFloat
    hi::Float64
    lo::Float64
end

"""
    ComplexDF64

`Complex{DoubleF64}`, a complex number with double-double real and imaginary parts.
"""
const ComplexDF64 = Complex{DoubleF64}

# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------

DoubleF64(x::DoubleF64) = DoubleF64(x.hi, x.lo)

function DoubleF64(x::Float64)
    return DoubleF64(x, 0.0)
end

function DoubleF64(x::Float32)
    return DoubleF64(convert(Float64, x), 0.0)
end

function DoubleF64(x::Float16)
    return DoubleF64(convert(Float64, x), 0.0)
end

# Integers below 2^53 in magnitude are exact in `hi`. A larger one leaves an
# integer remainder of at most half an ulp of `hi`, which `lo` holds exactly.
function DoubleF64(x::Integer)
    hi = convert(Float64, x)
    (abs(hi) < 0x1p53 || !isfinite(hi)) && return DoubleF64(hi, 0.0)
    return DoubleF64(hi, convert(Float64, x - trunc(BigInt, hi)))
end

function DoubleF64(x::Union{Int64, UInt64})
    hi = convert(Float64, x)
    abs(hi) < 0x1p53 && return DoubleF64(hi, 0.0)
    return DoubleF64(hi, convert(Float64, Int128(x) - trunc(Int128, hi)))
end

function DoubleF64(x::BigFloat)
    z = convert(Float64, x)
    # `x - z` is NaN once `x` overflows to an infinite `z`.
    isfinite(z) || return DoubleF64(z, 0.0)
    return DoubleF64(z, convert(Float64, x - z))
end

function DoubleF64(x::Irrational)
    return DoubleF64(big(x))
end

function DoubleF64(x::Rational)
    return DoubleF64(numerator(x)) / DoubleF64(denominator(x))
end

# Converts `x` rounding in the direction of `r`, as Base does for every
# `AbstractFloat`. Defining it here also resolves the ambiguity between Base's
# `(::Type{T})(x::Real, r::RoundingMode)` and the two-limb constructor.
function DoubleF64(x::Real, r::RoundingMode)
    y = DoubleF64(x)
    down = r isa RoundingMode{:Down} ||
        (r isa RoundingMode{:ToZero} && y > 0.0) ||
        (r isa RoundingMode{:FromZero} && y < 0.0)
    up = r isa RoundingMode{:Up} ||
        (r isa RoundingMode{:ToZero} && y < 0.0) ||
        (r isa RoundingMode{:FromZero} && y > 0.0)
    exact = exact_comparand(x)
    down && y > exact && return prevfloat(y)
    up && y < exact && return nextfloat(y)
    return y
end

# A value that orders against a `DoubleF64` without first being rounded to one:
# integers and rationals promote to `DoubleF64` or to a fixed-precision
# `BigFloat`, and an irrational to its `DoubleF64` rounding.
exact_comparand(x::Union{Integer, Rational}) = Rational{BigInt}(x)
exact_comparand(x::AbstractIrrational) = big(x)
exact_comparand(x::Real) = x

# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------

hi(x::DoubleF64) = x.hi
lo(x::DoubleF64) = x.lo

# ---------------------------------------------------------------------------
# Special values
# ---------------------------------------------------------------------------

Base.zero(::DoubleF64) = DoubleF64(0.0, 0.0)
Base.zero(::Type{DoubleF64}) = DoubleF64(0.0, 0.0)

Base.one(::DoubleF64) = DoubleF64(1.0, 0.0)
Base.one(::Type{DoubleF64}) = DoubleF64(1.0, 0.0)

# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

# Conversion design:
#
# - Conversions *to* `DoubleF64` are cheap and safe to define broadly because
#   the target type is fixed. Those methods are important for generic
#   `promote`/mixed arithmetic with ordinary Julia numbers.
# - Conversions *from* `DoubleF64` are intentionally kept on concrete
#   constructors such as `Float64(x)` and `Int64(x)`, rather than broad
#   `convert(::Type{T}, ::DoubleF64) where T <: Number` methods. The broad form
#   supersedes Base's generic number-conversion methods and triggers a large
#   invalidation cascade.
#   Measured with SnoopCompile on a minimal reproduction, the broad method
#   shape causes 419 unique invalidations; the narrowed shape used here causes 15.
# - We still provide the practical interop surface used by the package and by
#   generic Julia code: common signed/unsigned integer targets, common float
#   targets, and abstract `Integer`/`Signed`/`Unsigned` entry points.

# Concrete result-type constructors preserve the expected user-facing behavior
# without overriding Base's generic conversion fallback for every numeric type.
Base.Float64(a::DoubleF64) = a.hi
Base.Float32(a::DoubleF64) = Float32(a.hi)
Base.Float16(a::DoubleF64) = Float16(a.hi)
Base.BigFloat(a::DoubleF64) = big(a.hi) + big(a.lo)

# Integer-valued targets stay on constructors for the same reason: broad
# `convert(::Type{T}, ::DoubleF64)` definitions are the main invalidation trap.
Base.Int8(a::DoubleF64) = Int8(a.hi)
Base.Int16(a::DoubleF64) = Int16(a.hi)
Base.Int64(a::DoubleF64) = Int64(a.hi)
Base.Int32(a::DoubleF64) = Int32(a.hi)
Base.Int128(a::DoubleF64) = Int128(a.hi)
Base.UInt8(a::DoubleF64) = UInt8(a.hi)
Base.UInt16(a::DoubleF64) = UInt16(a.hi)
Base.UInt32(a::DoubleF64) = UInt32(a.hi)
Base.UInt64(a::DoubleF64) = UInt64(a.hi)
Base.UInt128(a::DoubleF64) = UInt128(a.hi)
Base.BigInt(a::DoubleF64) = BigInt(big(a.hi) + big(a.lo))
Base.Integer(a::DoubleF64) = Int64(a)
Base.Signed(a::DoubleF64) = Int64(a)
Base.Unsigned(a::DoubleF64) = UInt64(a)

# Broad conversions into `DoubleF64` are safe because the target type is fixed.
# This is what keeps `promote` and mixed arithmetic ergonomic with ordinary
# integers and floats.
Base.convert(::Type{DoubleF64}, x::DoubleF64) = x
Base.convert(::Type{DoubleF64}, x::AbstractFloat) = DoubleF64(x)
Base.convert(::Type{DoubleF64}, x::Irrational) = DoubleF64(x)
Base.convert(::Type{DoubleF64}, x::Integer) = DoubleF64(x)

# The promotion rules follow the same split: ordinary integers/floats promote to
# `DoubleF64`, while `BigInt`/`BigFloat` stay in the BigFloat tower.
Base.promote_rule(::Type{DoubleF64}, ::Type{<:Integer}) = DoubleF64
Base.promote_rule(::Type{DoubleF64}, ::Type{BigInt}) = BigFloat
Base.promote_rule(::Type{DoubleF64}, ::Type{BigFloat}) = BigFloat
Base.promote_rule(::Type{DoubleF64}, ::Type{<:AbstractFloat}) = DoubleF64

Base.big(x::DoubleF64) = big(x.hi) + big(x.lo)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

const double_2pi = DoubleF64(2 * BigFloat(Base.pi))
const double_pi = DoubleF64(BigFloat(Base.pi))
const double_pi2 = DoubleF64(BigFloat(Base.pi) * 0.5)
const double_pi4 = DoubleF64(BigFloat(Base.pi) * 0.25)
const double_3pi4 = DoubleF64(BigFloat(Base.pi) * 0.75)
const double_nan = DoubleF64(NaN, NaN)
const double_inf = DoubleF64(Inf)

const double_eps = 5.048709793414476e-29 # 2^-94, conservative for basic arithmetic

# A step of `double_eps * |hi|` exceeds the rounding error of adding it, so the sum
# lands strictly past `x`; the smallest subnormal floor keeps the step nonzero
# where `double_eps * |hi|` underflows. Adding through `+` renormalizes the limbs.
function Base.nextfloat(x::DoubleF64)
    isnan(x) && return x
    isinf(x.hi) && return x.hi > 0.0 ? x : -floatmax(DoubleF64)
    y = x + max(double_eps * abs(x.hi), nextfloat(0.0))
    return isfinite(y.hi) ? y : double_inf
end
Base.prevfloat(x::DoubleF64) = -nextfloat(-x)

# ---------------------------------------------------------------------------
# Addition
# ---------------------------------------------------------------------------

"""
    wide_add(a::Float64, b::Float64)

Add two `Float64`s with `DoubleF64` precision.
"""
@inline function wide_add(a::Float64, b::Float64)
    hi, lo = two_sum(a, b)
    return DoubleF64(hi, lo)
end

@inline function Base.:+(a::DoubleF64, b::Float64)
    hi, lo = two_sum(a.hi, b)
    lo += a.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

Base.:+(a::Float64, b::DoubleF64) = b + a
Base.:+(a::Integer, b::DoubleF64) = b + float(a)
Base.:+(a::Bool, b::DoubleF64) = b + float(a)
Base.:+(a::DoubleF64, b::Integer) = a + float(b)
Base.:+(a::DoubleF64, b::Bool) = a + float(b)

@inline function Base.:+(a::DoubleF64, b::DoubleF64)
    hi, lo = two_sum(a.hi, b.hi)
    lo += (a.lo + b.lo)
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

# ---------------------------------------------------------------------------
# Subtraction
# ---------------------------------------------------------------------------

@inline function Base.:-(a::DoubleF64, b::Float64)
    hi, lo = two_diff(a.hi, b)
    lo += a.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

@inline function Base.:-(a::Float64, b::DoubleF64)
    hi, lo = two_diff(a, b.hi)
    lo -= b.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

@inline function Base.:-(a::DoubleF64, b::DoubleF64)
    hi, lo = two_diff(a.hi, b.hi)
    lo += a.lo
    lo -= b.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

Base.:-(a::DoubleF64) = DoubleF64(-a.hi, -a.lo)

# ---------------------------------------------------------------------------
# Multiplication
# ---------------------------------------------------------------------------

@inline function Base.:*(a::DoubleF64, b::Float64)
    p1, p2 = two_prod(a.hi, b)
    p2 += a.lo * b
    p1, p2 = quick_two_sum(p1, p2)
    return DoubleF64(p1, p2)
end

Base.:*(a::Float64, b::DoubleF64) = b * a
Base.:*(a::Integer, b::DoubleF64) = b * float(a)
Base.:*(a::Bool, b::DoubleF64) = b * convert(Float64, a)
Base.:*(a::DoubleF64, b::Bool) = b ? a : zero(a)
Base.:*(a::DoubleF64, b::Integer) = a * float(b)

@inline function Base.:*(a::DoubleF64, b::DoubleF64)
    p1, p2 = two_prod(a.hi, b.hi)
    p2 += a.hi * b.lo + a.lo * b.hi
    p1, p2 = quick_two_sum(p1, p2)
    return DoubleF64(p1, p2)
end

# ---------------------------------------------------------------------------
# Division
# ---------------------------------------------------------------------------

@inline function Base.:/(a::DoubleF64, b::Float64)
    q1 = a.hi / b
    # Compute this - q1 * d
    p1, p2 = two_prod(q1, b)
    s, e = two_diff(a.hi, p1)
    e += a.lo
    e -= p2
    # get next approximation
    q2 = (s + e) / b
    # renormalize
    hi, lo = quick_two_sum(q1, q2)
    return DoubleF64(hi, lo)
end

@inline function Base.:/(a::DoubleF64, b::DoubleF64)
    q1 = a.hi / b.hi  # approximate quotient
    # compute this - q1 * dd
    r = b * q1
    s1, s2 = two_diff(a.hi, r.hi)
    s2 -= r.lo
    s2 += a.lo
    # get next approximation
    q2 = (s1 + s2) / b.hi
    # renormalize
    hi, lo = quick_two_sum(q1, q2)
    return DoubleF64(hi, lo)
end

Base.:/(a::Float64, b::DoubleF64) = DoubleF64(a) / b
Base.:/(a::Integer, b::DoubleF64) = float(a) / b
Base.:/(a::DoubleF64, b::Integer) = a / float(b)

Base.inv(a::DoubleF64) = 1.0 / a

# ---------------------------------------------------------------------------
# Remainder, mod, divrem
# ---------------------------------------------------------------------------

Base.rem(
    a::DoubleF64,
    b::Union{Float64, DoubleF64},
    r::RoundingMode{:ToZero} = RoundToZero,
) = a - round(a / b, r) * b
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, r::RoundingMode{:Nearest}) =
    a - round(a / b, r) * b
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, r::RoundingMode{:Up}) =
    a - round(a / b, r) * b
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, r::RoundingMode{:Down}) =
    a - round(a / b, r) * b
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, r::RoundingMode{:FromZero}) =
    a - round(a / b, r) * b
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, r::RoundingMode) =
    a - round(a / b, r) * b

@inline function Base.divrem(a::DoubleF64, b::DoubleF64)
    n = round(a / b)
    return n, a - n * b
end

function Base.mod(x::DoubleF64, y::DoubleF64)
    n = round(x / y)
    return (x - y * n)
end

# ---------------------------------------------------------------------------
# Powers and square root
# ---------------------------------------------------------------------------

"""
    square(x::DoubleF64)

Compute `x * x` more efficiently than the generic product of two `DoubleF64`s.
"""
@inline function square(a::DoubleF64)
    p1, p2 = two_square(a.hi)
    p2 += 2.0 * a.hi * a.lo
    p2 += a.lo * a.lo
    hi, lo = quick_two_sum(p1, p2)
    return DoubleF64(hi, lo)
end

square(a::Float64) = wide_square(a)

"""
    wide_square(x::Float64)

Convert `x` to a `DoubleF64` and compute `x*x`.
"""
@inline function wide_square(a::Float64)
    hi, lo = two_square(a)
    return DoubleF64(hi, lo)
end

# Implementation adapted from Base
@inline function power_by_squaring(x::DoubleF64, p::Integer)
    if p == 1
        return copy(x)
    elseif p == 0
        return one(x)
    elseif p == 2
        return square(x)
    end
    P = abs(p)
    t = trailing_zeros(P) + 1
    P >>= t
    while (t -= 1) > 0
        x = square(x)
    end
    y = x
    while P > 0
        t = trailing_zeros(P) + 1
        P >>= t
        while (t -= 1) >= 0
            x = square(x)
        end
        y *= x
    end
    if p < 0
        return 1.0 / y
    end
    return y
end

Base.:^(a::DoubleF64, p::Integer) = power_by_squaring(a, p)

@inline function Base.sqrt(a::DoubleF64)
    # Strategy: Use Karp's trick.  If x is an approximation to sqrt(a), then
    #
    #   sqrt(a) = a*x + [a - (a*x)^2] * x / 2   (approx)
    #
    # The approximation is accurate to twice the accuracy of x.
    if a.hi < 0
        throw(
            DomainError(
                "sqrt will only return a complex result if called with a complex argument.",
            ),
        )
    end
    if iszero(a)
        return zero(a)
    end
    x = inv(sqrt(a.hi))
    ax = a.hi * x
    return wide_add(ax, (a - square(ax)).hi * (x * 0.5))
end

# ---------------------------------------------------------------------------
# Comparison and equality
# ---------------------------------------------------------------------------

# A finite `hi` stands for `hi + lo` and an infinite `hi` for itself, whatever
# `lo` holds. A finite `hi` with a non-finite `lo` is NaN. Normalized limbs
# satisfy |lo| ≤ ulp(hi)/2, so the pair returned here orders values
# lexicographically, and a NaN `hi` makes every ordered comparison false.
@inline function limbs(a::DoubleF64)
    isinf(a.hi) && return (a.hi, 0.0)
    isfinite(a.lo) && return (a.hi, a.lo)
    return (NaN, NaN)
end

function Base.:<(a::DoubleF64, b::DoubleF64)
    a_hi, a_lo = limbs(a)
    b_hi, b_lo = limbs(b)
    return a_hi < b_hi || (a_hi == b_hi && a_lo < b_lo)
end

function Base.:<=(a::DoubleF64, b::DoubleF64)
    a_hi, a_lo = limbs(a)
    b_hi, b_lo = limbs(b)
    return a_hi < b_hi || (a_hi == b_hi && a_lo <= b_lo)
end

# Without this the fallback is `===`, which separates `0.0` from `-0.0` in either
# limb and equates two NaNs.
function Base.:(==)(a::DoubleF64, b::DoubleF64)
    a_hi, a_lo = limbs(a)
    b_hi, b_lo = limbs(b)
    return a_hi == b_hi && a_lo == b_lo
end

Base.:<(a::DoubleF64, b::Float64) = a < DoubleF64(b)
Base.:<(a::Float64, b::DoubleF64) = DoubleF64(a) < b
Base.:<=(a::DoubleF64, b::Float64) = a <= DoubleF64(b)
Base.:<=(a::Float64, b::DoubleF64) = DoubleF64(a) <= b
Base.:(==)(a::DoubleF64, b::Float64) = a == DoubleF64(b)
Base.:(==)(a::Float64, b::DoubleF64) = DoubleF64(a) == b

# Base's `==` with a `Rational` multiplies by the denominator and its `==` with a
# `BigInt` promotes to `BigFloat`; both round. The ordering is exact.
Base.:(==)(a::DoubleF64, q::Rational) = !isnan(a) && !(a < q) && !(q < a)
Base.:(==)(q::Rational, a::DoubleF64) = a == q
Base.:(==)(a::DoubleF64, n::BigInt) = a == Rational{BigInt}(n)
Base.:(==)(n::BigInt, a::DoubleF64) = a == n

# Base's `isequal` and `isless` for `AbstractFloat` build on `isnan`, `signbit`
# and `<`, which gives the IEEE total order with NaN last and -0.0 before 0.0.
Base.signbit(a::DoubleF64) = signbit(a.hi)

# `isequal` values hash alike: a NaN or a zero `lo` hashes as the `Float64` it
# equals, and any other value as the `BigFloat` that `==` promotes it to.
function Base.hash(a::DoubleF64, h::UInt)
    hi, lo = limbs(a)
    (iszero(lo) || isnan(hi)) && return hash(hi, h)
    return hash(big(hi) + big(lo), h)
end

# ---------------------------------------------------------------------------
# Predicates and special value queries
# ---------------------------------------------------------------------------

Base.iszero(a::DoubleF64) = a.hi == 0.0
Base.isone(a::DoubleF64) = a.hi == 1.0 && a.lo == 0.0
Base.abs(a::DoubleF64) = signbit(a.hi) ? -a : a

Base.eps(::DoubleF64) = double_eps
Base.eps(::Type{DoubleF64}) = double_eps

Base.floatmin(::Type{DoubleF64}) = 2.0041683600089728e-292  # = 2^(-1022 + 53)
Base.floatmax(::Type{DoubleF64}) =
    DoubleF64(1.79769313486231570815e+308, 9.97920154767359795037e+291)

# Exactly one of `isnan`, `isinf` and `isfinite` holds, matching `limbs`.
Base.isnan(a::DoubleF64) = isnan(a.hi) | (isfinite(a.hi) & !isfinite(a.lo))
Base.isinf(a::DoubleF64) = isinf(a.hi)
Base.isfinite(a::DoubleF64) = isfinite(a.hi) & isfinite(a.lo)

# ---------------------------------------------------------------------------
# Rounding
# ---------------------------------------------------------------------------

# Disambiguate specific RoundingModes that Base defines methods for on AbstractFloat
Base.round(a::DoubleF64, ::RoundingMode{:NearestTiesAway}) = round(a, RoundNearest) # fallback
Base.round(a::DoubleF64, ::RoundingMode{:NearestTiesUp}) = round(a, RoundNearest) # fallback
Base.round(a::DoubleF64, ::RoundingMode{:FromZero}) =
    a >= zero(a) ? floor(a + DoubleF64(0.5)) : ceil(a - DoubleF64(0.5))

@inline function Base.round(a::DoubleF64, r::RoundingMode = RoundNearest)
    hi = round(a.hi, r)
    lo = 0.0

    if hi == a.hi
        # High word is an integer already. Round the low word.
        lo = round(a.lo, r)
        # Renormalize. This is needed if hi = some integer, lo = 1/2.
        hi, lo = quick_two_sum(hi, lo)
    else
        # High word is not an integer.
        if abs(hi - a.hi) == 0.5 && a.lo < 0.0
            # There is a tie in the high word; consult the low word to break it.
            hi -= 1.0
        end
    end

    return DoubleF64(hi, lo)
end

@inline function Base.floor(a::DoubleF64)
    hi = floor(a.hi)
    lo = 0.0

    if hi == a.hi
        lo = floor(a.lo)
        hi, lo = quick_two_sum(hi, lo)
    end

    return DoubleF64(hi, lo)
end

# We keep typed integer rounding helpers private and concrete. The broad
# `floor(::Type{I}, ::DoubleF64) where I <: Integer` shape has the same
# invalidation problem as broad `convert` methods, and the current code only
# needs a concrete integer target.
@inline function floor_int64(a::DoubleF64)::Int64
    hi = floor(Int64, a.hi)
    lo = zero(Int64)
    if hi == a.hi
        lo = floor(Int64, a.lo)
    end
    return hi + lo
end

@inline function Base.ceil(a::DoubleF64)
    hi = ceil(a.hi)
    lo = 0.0

    if hi == a.hi
        lo = ceil(a.lo)
        hi, lo = quick_two_sum(hi, lo)
    end

    return DoubleF64(hi, lo)
end

@inline function ceil_int64(a::DoubleF64)::Int64
    hi = ceil(Int64, a.hi)
    lo = zero(Int64)
    if hi == a.hi
        lo = ceil(Int64, a.lo)
    end
    return hi + lo
end

Base.trunc(a::DoubleF64) = a.hi >= 0.0 ? floor(a) : ceil(a)
trunc_int64(a::DoubleF64)::Int64 = a.hi >= 0.0 ? floor_int64(a) : ceil_int64(a)
Base.trunc(::Type{Int64}, a::DoubleF64)::Int64 = trunc_int64(a)
Base.isinteger(x::DoubleF64)::Bool = iszero(x - trunc(x))

# ---------------------------------------------------------------------------
# Decompose, ldexp, mul_pwr2
# ---------------------------------------------------------------------------

# Base orders `Rational`s against `AbstractFloat`s through `decompose`. The exponent
# gap between the limbs is unbounded, so the exact numerator is a `BigInt`.
function Base.decompose(a::DoubleF64)::Tuple{BigInt, Int, Int}
    hi, lo = limbs(a)
    num1, pow1, den1 = Base.decompose(hi)
    (iszero(lo) || !isfinite(hi)) && return BigInt(num1), pow1, den1
    num2, pow2, den2 = Base.decompose(lo)
    pow = min(pow1, pow2)
    num = den1 * (BigInt(num1) << (pow1 - pow)) + den2 * (BigInt(num2) << (pow2 - pow))
    return abs(num), pow, signbit(num) ? -1 : 1
end

function Base.ldexp(a::DoubleF64, exp::Int)
    hi = ldexp(a.hi, exp)
    isfinite(hi) || return DoubleF64(hi, 0.0)
    return DoubleF64(hi, ldexp(a.lo, exp))
end

"""
    mul_pwr2(a::DoubleF64, b::Float64)

`a * b` where `b` is a power of 2. Exact when `b` is a power of 2.
"""
mul_pwr2(a::DoubleF64, b::Float64) = DoubleF64(a.hi * b, a.lo * b)

# ---------------------------------------------------------------------------
# Transcendental functions
# ---------------------------------------------------------------------------

# 1/n! for n = 1, …, 32, accurate to double-double precision.
const INV_FACTORIAL = ntuple(
    n -> DoubleF64(one(BigFloat) / BigFloat(factorial(big(n)))), 32,
)
const double_log2 = DoubleF64(log(BigFloat(2)))
const LOG2_F64 = 0.6931471805599453
# exp overflows above log(prevfloat(Inf)) and flushes to zero below log(nextfloat(0)).
const EXP_MAX = 709.79
const EXP_MIN = -745.2

"""
    exp(a::DoubleF64)

`m` is chosen so that `a - m·log 2` lies in `[-log2/2, log2/2]`; that remainder is
scaled down by 2⁹ so the Taylor series converges in a handful of terms, then the
result is squared back up nine times.
"""
function Base.exp(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    a.hi >= EXP_MAX && return double_inf
    a.hi <= EXP_MIN && return zero(DoubleF64)
    iszero(a) && return one(DoubleF64)

    m = round(a.hi / LOG2_F64)
    r = mul_pwr2(a - double_log2 * m, 1 / 512)

    r2 = r * r
    s = r + mul_pwr2(r2, 0.5)
    p = r2 * r
    for n in 3:11
        s += p * INV_FACTORIAL[n]
        p = p * r
    end
    # Undo the 1/512 scaling: exp(2r) - 1 = 2(exp(r) - 1) + (exp(r) - 1)².
    for _ in 1:9
        s = mul_pwr2(s, 2.0) + s * s
    end
    return ldexp(s + 1.0, Int(m))
end

# Taylor series on |x| <= π/4. The last retained term is below 2^-106 there.
function sin_taylor(x::DoubleF64)::DoubleF64
    x2 = x * x
    s = x
    p = x
    for n in 3:2:31
        p = p * x2
        t = p * INV_FACTORIAL[n]
        s = isodd((n - 1) ÷ 2) ? s - t : s + t
    end
    return s
end

function cos_taylor(x::DoubleF64)::DoubleF64
    x2 = x * x
    s = one(DoubleF64)
    p = one(DoubleF64)
    for n in 2:2:30
        p = p * x2
        t = p * INV_FACTORIAL[n]
        s = isodd(n ÷ 2) ? s - t : s + t
    end
    return s
end

function Base.sincos(a::DoubleF64)::Tuple{DoubleF64, DoubleF64}
    isfinite(a) || return (double_nan, double_nan)
    iszero(a) && return (zero(DoubleF64), one(DoubleF64))

    # `a - 2π·round(a/2π)` carries an absolute error of about |a|·2⁻¹⁰⁶, so past
    # |a| = 2⁵³ sum the angle from its two limbs, each of which Base reduces
    # exactly.
    if abs(a.hi) >= 0x1p53
        shi, chi = sincos(a.hi)
        slo, clo = sincos(a.lo)
        return (
            DoubleF64(shi * clo + chi * slo),
            DoubleF64(chi * clo - shi * slo),
        )
    end

    # Reduce to [-π, π], then to [-π/4, π/4] plus a quadrant index.
    t = a - double_2pi * round(a / double_2pi)
    q = round(t / double_pi2)
    t = t - double_pi2 * q
    s = sin_taylor(t)
    c = cos_taylor(t)

    j = mod(Int(trunc_int64(q)), 4)
    j == 0 && return (s, c)
    j == 1 && return (c, -s)
    j == 2 && return (-s, -c)
    return (-c, s)
end

Base.sin(a::DoubleF64)::DoubleF64 = sincos(a)[1]
Base.cos(a::DoubleF64)::DoubleF64 = sincos(a)[2]

# Past this magnitude e^-|a| sits below the double-double ulp of e^|a|, so both
# functions equal e^|a|/2 and forming `e ± 1/e` would yield NaN.
const SINH_LARGE = 40.0

function Base.cosh(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    isinf(a) && return double_inf
    iszero(a) && return one(DoubleF64)
    abs(a.hi) > SINH_LARGE && return exp(abs(a) - double_log2)
    e = exp(a)
    return mul_pwr2(e + inv(e), 0.5)
end

function Base.sinh(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    isinf(a) && return a.hi > 0.0 ? double_inf : -double_inf
    iszero(a) && return zero(DoubleF64)
    if abs(a.hi) > SINH_LARGE
        s = exp(abs(a) - double_log2)
        return a.hi > 0.0 ? s : -s
    end
    if abs(a.hi) > 0.05
        e = exp(a)
        return mul_pwr2(e - inv(e), 0.5)
    end
    # (e - 1/e)/2 cancels catastrophically near zero, so sum the series directly.
    x2 = a * a
    s = a
    p = a
    for n in 3:2:17
        p = p * x2
        s += p * INV_FACTORIAL[n]
    end
    return s
end

# Past this magnitude `1 - |tanh a| = 2e^(-2|a|)` sits below the double-double ulp
# of 1, so tanh saturates.
const TANH_SATURATE = 40.0

function Base.tanh(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    iszero(a) && return zero(a)
    if abs(a.hi) > TANH_SATURATE
        return a.hi > 0.0 ? one(DoubleF64) : -one(DoubleF64)
    end
    if abs(a.hi) > 0.05
        e = exp(a)
        e_inv = inv(e)
        return (e - e_inv) / (e + e_inv)
    end
    # `e ∓ 1/e` loses its leading digits near zero, where `sinh` sums a series
    # instead and `cosh = sqrt(1 + sinh²)` inherits that accuracy.
    s = sinh(a)
    return s / sqrt(one(DoubleF64) + square(s))
end

"""
    log(a::DoubleF64)

One Newton step on `exp` from a `Float64` seed, which doubles the ~53 correct bits
to the full double-double width.
"""
function Base.log(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    isone(a) && return zero(DoubleF64)
    iszero(a) && return -double_inf
    a.hi < 0.0 && throw(DomainError(a, "log of a negative DoubleF64 is not real"))
    isinf(a) && return double_inf

    # The Newton step evaluates `exp(-x)`, which underflows the double-double range
    # (`floatmin(DoubleF64) = 2e-292`) and loses the low limb once `a` leaves it.
    k = exponent(a.hi)
    m = ldexp(a, -k)

    # The correction is a difference of two values near 1, so `log(m)` carries the
    # absolute accuracy of `m * exp(-x)` (~2⁻¹⁰⁵), not its relative accuracy.
    x = DoubleF64(log(m.hi))
    x = x + m * exp(-x) - 1.0
    return x + double_log2 * k
end

"""
    atan(y::DoubleF64, x::DoubleF64)

One Newton step on whichever of `sin` or `cos` has the larger derivative at the
`Float64` seed angle, which doubles its ~53 correct bits.
"""
function Base.atan(y::DoubleF64, x::DoubleF64)::DoubleF64
    (isnan(x) || isnan(y)) && return double_nan
    if isinf(x) || isinf(y)
        # The approached axis or diagonal fixes the angle exactly.
        sy = isinf(y) ? sign(y.hi) : 0.0
        sx = isinf(x) ? sign(x.hi) : 0.0
        iszero(sx) && return sy > 0.0 ? double_pi2 : -double_pi2
        if iszero(sy)
            sx > 0.0 && return DoubleF64(copysign(0.0, y.hi))
            return signbit(y) ? -double_pi : double_pi
        end
        sx == sy && return sy > 0.0 ? double_pi4 : -double_3pi4
        return sy > 0.0 ? double_3pi4 : -double_pi4
    end
    # A zero `y` keeps its sign, and the sign of `x` (signed zeros included)
    # selects between the positive axis and π.
    if iszero(y)
        signbit(x.hi) || return DoubleF64(copysign(0.0, y.hi))
        return signbit(y.hi) ? -double_pi : double_pi
    end
    iszero(x) && return y.hi > 0.0 ? double_pi2 : -double_pi2
    iszero(x - y) && return y.hi > 0.0 ? double_pi4 : -double_3pi4
    iszero(x + y) && return y.hi > 0.0 ? double_3pi4 : -double_pi4

    # Scale out the common exponent so `x² + y²` cannot overflow or flush.
    e = exponent(max(abs(x.hi), abs(y.hi)))
    xs = ldexp(x, -e)
    ys = ldexp(y, -e)
    r = sqrt(square(xs) + square(ys))
    xx = xs / r
    yy = ys / r

    z = DoubleF64(atan(y.hi, x.hi))
    s, c = sincos(z)
    return abs(xx.hi) > abs(yy.hi) ? z + (yy - s) / c : z - (xx - c) / s
end

Base.atan(a::DoubleF64)::DoubleF64 = atan(a, one(DoubleF64))

function Base.tan(a::DoubleF64)::DoubleF64
    s, c = sincos(a)
    iszero(c) && return double_inf
    return s / c
end

function Base.asin(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    abs(a) > 1.0 && throw(DomainError(a, "asin is defined on [-1, 1]"))
    a == 1.0 && return double_pi2
    a == -1.0 && return -double_pi2
    return atan(a, sqrt(one(DoubleF64) - square(a)))
end

function Base.acos(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    abs(a) > 1.0 && throw(DomainError(a, "acos is defined on [-1, 1]"))
    a == 1.0 && return zero(DoubleF64)
    a == -1.0 && return double_pi
    return atan(sqrt(one(DoubleF64) - square(a)), a)
end

# ---------------------------------------------------------------------------
# ComplexDF64 transcendental functions
# ---------------------------------------------------------------------------
#
# Base's generic complex `exp`, `sqrt`, `sin`, `cos`, `sinh` and `cosh` already work
# over `DoubleF64`. These route through `log1p`, `asinh` and `typemax` instead,
# whose thresholds are tuned to `Float64`.

Base.log(z::ComplexDF64)::ComplexDF64 =
    ComplexDF64(log(abs(z)), atan(imag(z), real(z)))

# Base's `_cpow` needs a real `^` on the limbs, which has no direct algorithm here.
function Base.:^(z::ComplexDF64, w::ComplexDF64)::ComplexDF64
    if iszero(z)
        iszero(w) && return one(ComplexDF64)
        return real(w).hi > 0.0 ? zero(ComplexDF64) :
            ComplexDF64(double_nan, double_nan)
    end
    return exp(w * log(z))
end

# tan(x + iy) = (sin 2x + i sinh 2y) / (cos 2x + cosh 2y)
function Base.tan(z::ComplexDF64)::ComplexDF64
    x = real(z)
    y = imag(z)
    # cosh 2y dominates every other term, leaving ±i.
    abs(y.hi) > TANH_SATURATE &&
        return ComplexDF64(zero(DoubleF64), DoubleF64(sign(y.hi)))
    y2 = mul_pwr2(y, 2.0)
    s, c = sincos(mul_pwr2(x, 2.0))
    d = c + cosh(y2)
    return ComplexDF64(s / d, sinh(y2) / d)
end

# tanh(x + iy) = (sinh 2x + i sin 2y) / (cosh 2x + cos 2y)
function Base.tanh(z::ComplexDF64)::ComplexDF64
    x = real(z)
    y = imag(z)
    abs(x.hi) > TANH_SATURATE &&
        return ComplexDF64(DoubleF64(sign(x.hi)), zero(DoubleF64))
    x2 = mul_pwr2(x, 2.0)
    s, c = sincos(mul_pwr2(y, 2.0))
    d = cosh(x2) + c
    return ComplexDF64(sinh(x2) / d, s / d)
end

# asin(z) = -i log(iz + √(1 - z²)), acos(z) = -i log(z + i√(1 - z²)).
# Near the origin the log argument is near 1, where `abs` retains only absolute
# accuracy: `asin(1e-8)` is relative-accurate to ~1e-24, not to the full width.
function Base.asin(z::ComplexDF64)::ComplexDF64
    r = sqrt(one(ComplexDF64) - z * z)
    w = log(ComplexDF64(real(r) - imag(z), imag(r) + real(z)))
    return ComplexDF64(imag(w), -real(w))
end

function Base.acos(z::ComplexDF64)::ComplexDF64
    r = sqrt(one(ComplexDF64) - z * z)
    w = log(ComplexDF64(real(z) - imag(r), imag(z) + real(r)))
    return ComplexDF64(imag(w), -real(w))
end

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

function Base.show(io::IO, x::DoubleF64)
    return Printf.@printf io "%.32g" big(x)
end
