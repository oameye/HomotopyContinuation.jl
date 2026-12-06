struct TruncatedTaylorSeries{N, T}
    val::NTuple{N, T}

    function TruncatedTaylorSeries{N, T}(val::Tuple{T, Vararg{T}}) where {N, T}
        return new{N, T}(val)
    end

    function TruncatedTaylorSeries(val::Tuple{T, Vararg{T}}) where {T}
        return new{length(val), T}(val)
    end
end
const TTS{N, T} = TruncatedTaylorSeries{N, T}

TTS(v::Tuple) = TTS(promote(v...))

TTS(x::Number) = TTS((x,))

function TTS{N, T}(x::S) where {N, T, S <: Number}
    return convert(TTS{N, T}, x)
end

Base.show(io::IO, x::TruncatedTaylorSeries) = show(io, x.val)
Base.eltype(::TTS{N, T}) where {N, T} = T
Base.length(::TTS{N, T}) where {N, T} = N

Base.getindex(x::TTS{N, T}, k::Integer) where {N, T} = x.val[k + 1]

Base.iterate(x::TruncatedTaylorSeries) = iterate(x.val)
Base.iterate(x::TruncatedTaylorSeries, s) = iterate(x.val, s)

Base.:(==)(tx::TruncatedTaylorSeries, ty::TruncatedTaylorSeries) = tx.val == ty.val

Base.zero(::TTS{N, T}) where {N, T} = convert(TTS{N, T}, zero(T))
Base.zero(::Type{TTS{N, T}}) where {N, T} = convert(TTS{N, T}, zero(T))
Base.one(::TTS{N, T}) where {N, T} = convert(TTS{N, T}, one(T))
Base.one(::Type{TTS{N, T}}) where {N, T} = convert(TTS{N, T}, one(T))

function Base.convert(
        ::Type{TTS{N, T}},
        x::TTS{K, S},
    ) where {N, T, K, S}
    return TTS(
        ntuple(Val(N)) do i
            if i <= K
                convert(T, x.val[i])
            else
                zero(T)
            end
        end
    )
end

function Base.convert(
        ::Type{TTS{N, T}},
        x::S,
    ) where {N, T, S <: Number}
    return TTS(
        ntuple(Val(N)) do i
            if i == 1
                convert(T, x)
            else
                zero(T)
            end
        end
    )
end

function Base.convert(
        ::Type{TTS{N, T}},
        x::Tuple,
    ) where {N, T}
    return convert(TTS{N, T}, TTS(x))
end

Base.:*(c::Number, x::TTS{N, T}) where {N, T} = TTS(ntuple(i -> c * x.val[i], Val(N)))
Base.:*(x::TTS{N, T}, c::Number) where {N, T} = TTS(ntuple(i -> x.val[i] * c, Val(N)))
Base.:+(x::TTS{N, T}, y::TTS{N, T}) where {N, T} = TTS(ntuple(i -> x.val[i] + y.val[i], Val(N)))
Base.:-(x::TTS{N, T}, y::TTS{N, T}) where {N, T} = TTS(ntuple(i -> x.val[i] - y.val[i], Val(N)))
Base.:-(x::TTS{N, T}) where {N, T} = TTS(ntuple(i -> -x.val[i], Val(N)))


"""
    TaylorVector{N,T}(n::Integer)

A vector of `n` truncated Taylor series with `N` coefficients of type `T`, the
input and output type of [`taylor!`](@ref). `tv[i] = (x₀, x₁, …)` sets the
coefficients of entry `i`, and `tv[i][k]` returns its order-`k` coefficient for
`k = 0, …, N-1`. A new `TaylorVector` is zero.
"""
struct TaylorVector{N, T} <: AbstractVector{TTS{N, T}}
    data::FSMat{T}
end

function TaylorVector{N, T}(n::Integer) where {N, T}
    return TaylorVector{N, T}(FSMat{T}(zeros(T, N, n)))
end

Base.length(tv::TaylorVector) = size(tv.data, 2)
Base.size(tv::TaylorVector) = (length(tv),)
Base.eltype(::Type{TaylorVector{N, T}}) where {N, T} = TTS{N, T}
Base.IndexStyle(::Type{<:TaylorVector}) = IndexLinear()
Base.fill!(tv::TaylorVector, x) = (fill!(tv.data, x); tv)

@generated function vectors(tv::TaylorVector{N}) where {N}
    return Expr(:tuple, (:(view(tv.data, $k, :)) for k in 1:N)...)
end

@generated function Base.getindex(tv::TaylorVector{N, T}, i::Integer) where {N, T}
    return quote
        Base.@_propagate_inbounds_meta
        x = tv.data
        TTS($(Expr(:tuple, (:(x[$k, i]) for k in 1:N)...)))
    end
end

function Base.setindex!(tv::TaylorVector{N, T}, x, i::Integer) where {N, T}
    return setindex!(tv, convert(TTS{N, T}, x), i)
end

@generated function Base.setindex!(
        tv::TaylorVector{N, T},
        x::TTS{N, T},
        i::Integer,
    ) where {N, T}
    return quote
        Base.@_propagate_inbounds_meta
        d = tv.data
        $((:(d[$k, i] = x.val[$k]) for k in 1:N)...)
        x
    end
end

@inline function taylor_op_identity(a::TTS{N, T}) where {N, T}
    return a
end

@generated function taylor_op_neg(a::TTS{N, T}) where {N, T}
    terms = Expr[:(-(a.val[$k])) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_add(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    terms = Expr[:(a.val[$k] + b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_sub(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    terms = Expr[:(a.val[$k] - b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

function expr_sum(terms::Vector{Expr})::Expr
    acc = terms[1]
    for i in 2:length(terms)
        acc = Expr(:call, :+, acc, terms[i])
    end
    return acc
end

function cauchy_product_exprs(N::Int)::Vector{Expr}
    exprs = Vector{Expr}(undef, N)
    for k in 1:N
        terms = Expr[:(a.val[$j] * b.val[$(k + 1 - j)]) for j in 1:k]
        exprs[k] = expr_sum(terms)
    end
    return exprs
end

@generated function taylor_op_mul(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    exprs = cauchy_product_exprs(N)
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

# c[0] = a[0] / b[0]
# c[k] = (a[k] - Σ_{j=0}^{k-1} c[j] * b[k-j]) / b[0]
@generated function taylor_op_div(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    stmts = Expr[]
    push!(stmts, :(c1 = a.val[1] / b.val[1]))
    for k in 2:N
        sum_terms = Expr[]
        for j in 1:(k - 1)
            push!(sum_terms, :($(Symbol(:c, j)) * b.val[$(k + 1 - j)]))
        end
        sum_expr = expr_sum(sum_terms)
        push!(stmts, :($(Symbol(:c, k)) = (a.val[$k] - $sum_expr) / b.val[1]))
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# c[0] = 1 / a[0]
# c[k] = -(Σ_{j=0}^{k-1} c[j] * a[k-j]) / a[0]  for k >= 1
@generated function taylor_op_inv(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    push!(stmts, :(c1 = inv(a.val[1])))
    for k in 2:N
        sum_terms = Expr[]
        for j in 1:(k - 1)
            push!(sum_terms, :($(Symbol(:c, j)) * a.val[$(k + 1 - j)]))
        end
        sum_expr = expr_sum(sum_terms)
        push!(stmts, :($(Symbol(:c, k)) = -($sum_expr * c1)))
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# c[k] = Σ_{j=0}^{k} a[j]*a[k-j]
#       = 2 * Σ_{j=0}^{floor((k-1)/2)} a[j]*a[k-j]  + (iseven(k) ? a[k/2]^2 : 0)
@generated function taylor_op_sqr(a::TTS{N, T}) where {N, T}
    exprs = Vector{Expr}(undef, N)
    for k in 1:N
        ord = k - 1
        if ord == 0
            exprs[k] = :(a.val[1] * a.val[1])
        elseif isodd(ord)
            half = div(ord, 2)
            if half == 0
                exprs[k] = :(2 * a.val[1] * a.val[2])
            else
                # For odd orders, the symmetric pairs are (0, ord), (1, ord-1), ...
                # so the 1-indexed loop must include half+1 terms.
                terms = Expr[]
                for j in 1:(half + 1)
                    push!(terms, :(a.val[$j] * a.val[$(ord + 2 - j)]))
                end
                sum_expr = expr_sum(terms)
                exprs[k] = :(2 * ($sum_expr))
            end
        else
            half = div(ord, 2)
            mid = half + 1
            terms = Expr[]
            for j in 1:half
                push!(terms, :(a.val[$j] * a.val[$(ord + 2 - j)]))
            end
            if isempty(terms)
                exprs[k] = :(a.val[$mid] * a.val[$mid])
            else
                sum_expr = expr_sum(terms)
                exprs[k] = :(2 * ($sum_expr) + a.val[$mid] * a.val[$mid])
            end
        end
    end
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@inline function taylor_op_cb(a::TTS{N, T}) where {N, T}
    return taylor_op_mul(taylor_op_sqr(a), a)
end

@inline function taylor_op_invsqr(a::TTS{N, T}) where {N, T}
    return taylor_op_inv(taylor_op_sqr(a))
end

# c[0] = sqrt(a[0])
# c[1] = a[1] / (2 * c[0])
# c[k] = (a[k] - Σ_{j=1}^{k-1} c[j]*c[k-j]) / (2*c[0])  for k >= 2
@generated function taylor_op_sqrt(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    push!(stmts, :(c1 = sqrt(a.val[1])))
    push!(stmts, :(two_c1 = c1 + c1))
    if N >= 2
        push!(stmts, :(c2 = a.val[2] / two_c1))
    end
    for k in 3:N
        sum_terms = Expr[]
        for j in 2:(k - 1)
            push!(sum_terms, :($(Symbol(:c, j)) * $(Symbol(:c, k + 1 - j))))
        end
        sum_expr = expr_sum(sum_terms)
        push!(stmts, :($(Symbol(:c, k)) = (a.val[$k] - $sum_expr) / two_c1))
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# The recurrence below divides by `a[0]`, so a series with a vanishing constant
# term goes through division-free repeated squaring instead. Its coefficients are
# finite (`a[0] = 0` and `r > 0` give `a^r = O(t^r)`), which the recurrence would
# report as `Inf * 0 = NaN`. A negative `r` at `a[0] = 0` is a genuine pole and
# keeps the non-finite result.
@inline function taylor_op_pow_int(a::TTS{N, T}, r::I) where {N, T, I <: Integer}
    if N > 1 && iszero(a.val[1]) && r > 0
        return taylor_pow_by_squaring(a, r)
    end
    return taylor_op_pow_int_recurrence(a, r)
end

# `r ≥ 1`, so at most `2 log₂ r` truncated multiplications, each of which is a
# short unrolled convolution.
function taylor_pow_by_squaring(a::TTS{N, T}, r::I) where {N, T, I <: Integer}
    n = r
    base = a
    result = one(TTS{N, T})
    while n > 0
        if isodd(n)
            result = taylor_op_mul(result, base)
        end
        n >>= 1
        n > 0 && (base = taylor_op_sqr(base))
    end
    return result
end

# Logarithmic differentiation recurrence:
# w[0] = a[0]^r
# w[k] = (1/k) * (1/a[0]) * Σ_{j=1}^{k} (r*j - (k-j)) * a[j] * w[k-j]
# This is the standard recurrence from Griewank & Walther (Chapter 13). It is
# generic in `r`; only the order-0 term needs to know whether `r` is an integer.
function taylor_pow_recurrence_expr(N::Int, w0_call::Symbol)::Expr
    stmts = Expr[]
    push!(stmts, :(w1 = $w0_call(a.val[1], r)))
    if N >= 2
        push!(stmts, :(a0_inv = inv(a.val[1])))
    end
    for k in 2:N
        sum_terms = Expr[]
        for j in 1:(k - 1)
            push!(
                sum_terms,
                :(
                    $j * r * a.val[$(j + 1)] * $(Symbol(:w, k - j)) -
                        $(k - 1 - j) * a.val[$(j + 1)] * $(Symbol(:w, k - j))
                ),
            )
        end
        sum_expr = expr_sum(sum_terms)
        push!(stmts, :($(Symbol(:w, k)) = a0_inv * ($sum_expr) / $(k - 1)))
    end
    wvars = Symbol[Symbol(:w, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, wvars...)))
    end
end

@generated function taylor_op_pow_int_recurrence(
        a::TTS{N, T}, r::I,
    ) where {N, T, I <: Integer}
    return taylor_pow_recurrence_expr(N, :op_pow_int)
end

@generated function taylor_op_pow_recurrence(
        a::TTS{N, T}, r::R,
    ) where {N, T, R <: Number}
    return taylor_pow_recurrence_expr(N, :op_pow)
end

# The exponent is a constant slot, so only its order-0 coefficient carries anything.
# A vanishing `a[0]` is a branch point, and the recurrence reports it as non-finite.
@inline taylor_op_pow(a::TTS{N, T}, r::TTS{N, S}) where {N, T, S} =
    taylor_op_pow_recurrence(a, r.val[1])

# Coupled recurrence (0-indexed):
# s[0] = sin(a[0]),  c[0] = cos(a[0])
# s[k] = (1/k) * Σ_{j=1}^{k} j * a[j] * c[k-j]
# c[k] = -(1/k) * Σ_{j=1}^{k} j * a[j] * s[k-j]
@generated function taylor_op_sin(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    if N == 1
        push!(stmts, :(s1 = sin(a.val[1])))
    else
        push!(stmts, :((s1, c1) = sincos(a.val[1])))
        for k in 2:N
            sum_terms = Expr[]
            for j in 1:(k - 1)
                push!(sum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:c, k - j))))
            end
            sum_expr = expr_sum(sum_terms)
            push!(stmts, :($(Symbol(:s, k)) = ($sum_expr) / $(k - 1)))
            csum_terms = Expr[]
            for j in 1:(k - 1)
                push!(csum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:s, k - j))))
            end
            csum_expr = expr_sum(csum_terms)
            push!(stmts, :($(Symbol(:c, k)) = -($csum_expr) / $(k - 1)))
        end
    end
    svars = Symbol[Symbol(:s, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, svars...)))
    end
end

@generated function taylor_op_cos(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    if N == 1
        push!(stmts, :(c1 = cos(a.val[1])))
    else
        push!(stmts, :((s1, c1) = sincos(a.val[1])))
        for k in 2:N
            sum_terms = Expr[]
            for j in 1:(k - 1)
                push!(sum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:c, k - j))))
            end
            sum_expr = expr_sum(sum_terms)
            push!(stmts, :($(Symbol(:s, k)) = ($sum_expr) / $(k - 1)))
            csum_terms = Expr[]
            for j in 1:(k - 1)
                push!(csum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:s, k - j))))
            end
            csum_expr = expr_sum(csum_terms)
            push!(stmts, :($(Symbol(:c, k)) = -($csum_expr) / $(k - 1)))
        end
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# e[0] = exp(a[0])
# e[k] = (1/k) * Σ_{j=1}^{k} j * a[j] * e[k-j]
@generated function taylor_op_exp(a::TTS{N, T}) where {N, T}
    stmts = Expr[:(e1 = exp(a.val[1]))]
    for k in 2:N
        terms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:e, k - j))) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:e, k)) = ($(expr_sum(terms))) / $(k - 1)))
    end
    evars = Symbol[Symbol(:e, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, evars...)))
    end
end

# l[0] = log(a[0]) on the principal branch. For k ≥ 1, use
# l′ = a′ / a with b = 1/a:
# l[k] = (1/k) * Σ_{j=1}^{k} j * a[j] * b[k-j].
@generated function taylor_op_log(a::TTS{N, T}) where {N, T}
    stmts = Expr[:(l1 = log(a.val[1]))]
    if N >= 2
        push!(stmts, :(b = taylor_op_inv(a)))
        for k in 1:(N - 1)
            terms = Expr[
                :($j * a.val[$(j + 1)] * b.val[$(k - j + 1)]) for j in 1:k
            ]
            push!(stmts, :($(Symbol(:l, k + 1)) = ($(expr_sum(terms))) / $k))
        end
    end
    lvars = Symbol[Symbol(:l, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, lvars...)))
    end
end

# Coupled recurrence, as for sin/cos but with no sign flip:
# s[k] = (1/k) * Σ_{j=1}^{k} j * a[j] * c[k-j]
# c[k] = (1/k) * Σ_{j=1}^{k} j * a[j] * s[k-j]
function taylor_hyperbolic_stmts(N::Int)::Vector{Expr}
    stmts = Expr[:(s1 = sinh(a.val[1])), :(c1 = cosh(a.val[1]))]
    for k in 2:N
        sterms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:c, k - j))) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:s, k)) = ($(expr_sum(sterms))) / $(k - 1)))
        cterms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:s, k - j))) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:c, k)) = ($(expr_sum(cterms))) / $(k - 1)))
    end
    return stmts
end

@generated function taylor_op_sinh(a::TTS{N, T}) where {N, T}
    stmts = N == 1 ? Expr[:(s1 = sinh(a.val[1]))] : taylor_hyperbolic_stmts(N)
    svars = Symbol[Symbol(:s, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, svars...)))
    end
end

@generated function taylor_op_cosh(a::TTS{N, T}) where {N, T}
    stmts = N == 1 ? Expr[:(c1 = cosh(a.val[1]))] : taylor_hyperbolic_stmts(N)
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# `t' = u·a'` with `u = 1 + t²` for tan and `u = 1 - t²` for tanh, so
# t[k] = (1/k) * Σ_{j=1}^{k} j * a[j] * u[k-j],  u = ±(t ⋆ t) shifted by 1.
function taylor_tangent_stmts(N::Int, t0::Symbol, sign::Int)::Vector{Expr}
    stmts = Expr[:(t1 = $t0(a.val[1]))]
    for k in 1:(N - 1)
        sq = expr_sum(
            Expr[:($(Symbol(:t, i)) * $(Symbol(:t, k + 1 - i))) for i in 1:k],
        )
        push!(
            stmts,
            k == 1 ? :($(Symbol(:u, 1)) = one(T) + $sign * $sq) :
                :($(Symbol(:u, k)) = $sign * $sq),
        )
        terms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:u, k + 1 - j))) for j in 1:k]
        push!(stmts, :($(Symbol(:t, k + 1)) = ($(expr_sum(terms))) / $k))
    end
    return stmts
end

@generated function taylor_op_tan(a::TTS{N, T}) where {N, T}
    stmts = taylor_tangent_stmts(N, :tan, 1)
    tvars = Symbol[Symbol(:t, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, tvars...)))
    end
end

@generated function taylor_op_tanh(a::TTS{N, T}) where {N, T}
    stmts = taylor_tangent_stmts(N, :tanh, -1)
    tvars = Symbol[Symbol(:t, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, tvars...)))
    end
end

# `y' · g = a'` with `g = √(1 - a²)`, so
# y[k] = (k*a[k] - Σ_{j=1}^{k-1} j*y[j]*g[k-j]) / (k*g[0]).
@generated function taylor_asin_from(a::TTS{N, T}, g::TTS{N, T}) where {N, T}
    stmts = Expr[:(y1 = asin(a.val[1]))]
    for k in 2:N
        m = k - 1
        expr = :($m * a.val[$k])
        if m >= 2
            sub = expr_sum(
                Expr[
                    :($j * $(Symbol(:y, j + 1)) * g.val[$(m - j + 1)]) for j in 1:(m - 1)
                ],
            )
            expr = :($expr - ($sub))
        end
        push!(stmts, :($(Symbol(:y, k)) = ($expr) / ($m * g.val[1])))
    end
    yvars = Symbol[Symbol(:y, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, yvars...)))
    end
end

@inline function taylor_op_asin(a::TTS{N, T}) where {N, T}
    N == 1 && return TTS((asin(a.val[1]),))
    return taylor_asin_from(a, taylor_op_sqrt(taylor_op_sub(one(TTS{N, T}), taylor_op_sqr(a))))
end

# acos = π/2 - asin, so every coefficient past the first is negated.
@generated function taylor_op_acos(a::TTS{N, T}) where {N, T}
    N == 1 && return :(TTS((acos(a.val[1]),)))
    vars = Any[:(acos(a.val[1]))]
    for k in 2:N
        push!(vars, :(-y.val[$k]))
    end
    return quote
        Base.@_inline_meta
        y = taylor_op_asin(a)
        TTS($(Expr(:tuple, vars...)))
    end
end

@generated function taylor_op_muladd(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T}
    cp = cauchy_product_exprs(N)
    exprs = Expr[:($(cp[k]) + c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_mulsub(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T}
    cp = cauchy_product_exprs(N)
    exprs = Expr[:($(cp[k]) - c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_submul(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T}
    cp = cauchy_product_exprs(N)
    exprs = Expr[:(c.val[$k] - $(cp[k])) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@inline taylor_op_add3(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T} =
    taylor_op_add(taylor_op_add(a, b), c)
@inline taylor_op_add4(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T}) where {N, T} =
    taylor_op_add(taylor_op_add(a, b), taylor_op_add(c, d))
@inline taylor_op_mul3(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T} =
    taylor_op_mul(taylor_op_mul(a, b), c)
@inline taylor_op_mul4(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T}) where {N, T} =
    taylor_op_mul(taylor_op_mul(a, b), taylor_op_mul(c, d))
@inline taylor_op_mulmuladd(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T}) where {N, T} =
    taylor_op_add(taylor_op_mul(a, b), taylor_op_mul(c, d))
@inline taylor_op_mulmulsub(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T}) where {N, T} =
    taylor_op_sub(taylor_op_mul(a, b), taylor_op_mul(c, d))
