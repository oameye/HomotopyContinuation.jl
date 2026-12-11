"""
    trace_test

The trace test of a set of points on a variety: whether their barycenter moves
linearly as the slice through them translates, which holds exactly when the
points are all the points of the slice[^LRS18]. Returns a [`TraceTestResult`](@ref).
HomotopyContinuation defines no method; NumericalAlgebraicGeometry adds
`trace_test(W)` for a witness set.

[^LRS18]: Leykin, Rodriguez, Sottile. "Trace test." Arnold Math. J. 4.1 (2018).
"""
function trace_test end

"""
    TraceTestCode.CONCLUSIVE
    TraceTestCode.POINT_LOST

How a [`trace_test`](@ref) ended: `CONCLUSIVE` when every witness point reached
both translates and the residual was computed, `POINT_LOST` when a witness point
did not arrive at a translate as a distinct nonsingular solution, so no residual
exists.
"""
@enumx TraceTestCode::Int8 begin
    CONCLUSIVE
    POINT_LOST
end

"""
    TraceTestResult(code::TraceTestCode.T, residual::Float64, seed::UInt32)

The outcome of a [`trace_test`](@ref) run with seed `seed`: its
[`return_code`](@ref) `code`, and, when [`has_trace_test`](@ref) holds, the
[`trace_residual`](@ref) `residual`, which is ignored otherwise.
"""
struct TraceTestResult
    code::TraceTestCode.T
    residual::Float64
    seed::UInt32
end

return_code(t::TraceTestResult)::TraceTestCode.T = t.code

"""
    statistics(t::TraceTestResult) -> NamedTuple

The seed of the run that reached the verdict, under the key `seed`.
"""
statistics(t::TraceTestResult)::@NamedTuple{seed::UInt32} = (; seed = t.seed)

"""
    has_trace_test(t::TraceTestResult) -> Bool

Whether the trace test is conclusive, so that [`trace_residual`](@ref) exists.
"""
has_trace_test(t::TraceTestResult)::Bool = t.code == TraceTestCode.CONCLUSIVE

"""
    trace_residual(t::TraceTestResult) -> Float64

The second difference of the sums of the points on three equally spaced parallel
slices, over the sum of the norms of the points on the middle one. It vanishes for
a complete witness set, up to the points' relative accuracy, and does not depend on
the scale of the coordinates. Throws an `ArgumentError` unless [`has_trace_test`](@ref) holds.
"""
function trace_residual(t::TraceTestResult)::Float64
    has_trace_test(t) || throw(
        ArgumentError(
            "a witness point did not arrive at a translate, so the trace test has " *
                "no residual; check `has_trace_test(t)` first.",
        ),
    )
    return t.residual
end

function Base.show(io::IO, t::TraceTestResult)
    if has_trace_test(t)
        print(io, "TraceTestResult: residual ", t.residual)
    else
        print(io, "TraceTestResult: ", t.code)
    end
    return
end
