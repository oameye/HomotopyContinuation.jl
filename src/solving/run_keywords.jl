# The run keywords enter here, once per problem kind: every `solve` and `init`
# method takes the `RunSettings` as its last argument.
const SolveProblem = Union{
    CloneableSystem, HomotopyLike, WitnessSet, AbstractVector{<:WitnessSet},
}

for (f, P) in ((:solve, :(Union{SolveProblem, Function})), (:(CommonSolve.init), :SolveProblem))
    @eval function $f(problem::$P, args...; run...)
        # Without this, a call no method takes would append settings forever.
        any(a -> a isa RunSettings, args) && throw(MethodError($f, (problem, args...)))
        return $f(problem, args..., RunSettings(; run...))
    end
end

# CommonSolve owns `init` and Base owns `Function`, so a homotopy builder's `init`
# names its `Continuation` to stay off other packages' methods.
CommonSolve.init(build_homotopy::Function, starts, alg::Continuation; run...) =
    CommonSolve.init(build_homotopy, starts, alg, RunSettings(; run...))
