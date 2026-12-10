@data SystemBackend begin
    struct Interpreted
        sys::InterpretedSystem
    end
    struct CompiledEval
        sys::CompiledEvalSystem
    end
    struct CompiledAll
        sys::CompiledAllSystem
    end
    struct TotalDegreeStart
        sys::TotalDegreeStartSystem
    end
    struct AffineChart
        sys::AffineChartSystem{SystemBackend}
    end
    struct Sliced
        sys::SlicedSystem{SystemBackend}
    end
    struct Randomized
        sys::RandomizedSystem{SystemBackend}
    end
    struct Composed
        sys::ComposedSystem{SystemBackend}
    end
    struct BoundParameter
        sys::BoundParameterSystem{SystemBackend}
    end
    struct StartPair
        sys::StartPairSystem{SystemBackend}
    end
end

const SystemEvaluator = typeof(SystemBackend.TotalDegreeStart(TotalDegreeStartSystem(Int[])))

SystemEvaluator(F::InterpretedSystem)::SystemEvaluator = SystemBackend.Interpreted(F)
SystemEvaluator(F::CompiledEvalSystem)::SystemEvaluator = SystemBackend.CompiledEval(F)
SystemEvaluator(F::CompiledAllSystem)::SystemEvaluator = SystemBackend.CompiledAll(F)
SystemEvaluator(F::TotalDegreeStartSystem)::SystemEvaluator =
    SystemBackend.TotalDegreeStart(F)
SystemEvaluator(F::AffineChartSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.AffineChart(F)
SystemEvaluator(F::SlicedSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.Sliced(F)
SystemEvaluator(F::RandomizedSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.Randomized(F)
SystemEvaluator(F::ComposedSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.Composed(F)
SystemEvaluator(F::BoundParameterSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.BoundParameter(F)
SystemEvaluator(F::StartPairSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.StartPair(F)

function (kernels::EvaluatorKernels)()::SystemEvaluator
    kernels.mode == CompileMode.INTERPRETED &&
        return SystemEvaluator(InterpretedSystem(kernels))
    kernels.mode == CompileMode.COMPILED &&
        return SystemEvaluator(CompiledEvalSystem(kernels))
    return SystemEvaluator(CompiledAllSystem(kernels))
end

sliced_evaluator(
    inner::SystemEvaluator, L::LinearSubspace, chart::Vector{ComplexF64},
)::SystemEvaluator = SystemEvaluator(SlicedSystem(inner, L, chart))

randomized_evaluator(
    inner::SystemEvaluator, A::FSMat{ComplexF64}, perm::Vector{Int},
)::SystemEvaluator = SystemEvaluator(RandomizedSystem(inner, A, perm))

composition_evaluator(
    g::SystemEvaluator, f::SystemEvaluator, f_scale::AbstractVector{Float64},
)::SystemEvaluator = SystemEvaluator(ComposedSystem(g, f, f_scale))

function clone_system_evaluator(S::SystemEvaluator)::SystemEvaluator
    return @match S begin
        SystemBackend.Interpreted(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.CompiledEval(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.CompiledAll(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.TotalDegreeStart(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.AffineChart(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.Sliced(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.Randomized(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.Composed(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.BoundParameter(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.StartPair(sys) => SystemEvaluator(clone_system(sys))
    end
end

# Rebuilding ensures copied evaluators never alias mutable interpreter tapes.
Base.deepcopy_internal(S::SystemEvaluator, stackdict::IdDict)::SystemEvaluator =
    get!(() -> clone_system_evaluator(S), stackdict, S)

function Base.size(S::SystemEvaluator)::Tuple{Int, Int}
    return @match S begin
        SystemBackend.Interpreted(sys) => size(sys)
        SystemBackend.CompiledEval(sys) => size(sys)
        SystemBackend.CompiledAll(sys) => size(sys)
        SystemBackend.TotalDegreeStart(sys) => size(sys)
        SystemBackend.AffineChart(sys) => size(sys)
        SystemBackend.Sliced(sys) => size(sys)
        SystemBackend.Randomized(sys) => size(sys)
        SystemBackend.Composed(sys) => size(sys)
        SystemBackend.BoundParameter(sys) => size(sys)
        SystemBackend.StartPair(sys) => size(sys)
    end
end

function nparameters(S::SystemEvaluator)::Int
    return @match S begin
        SystemBackend.Interpreted(sys) => nparameters(sys)
        SystemBackend.CompiledEval(sys) => nparameters(sys)
        SystemBackend.CompiledAll(sys) => nparameters(sys)
        SystemBackend.TotalDegreeStart(sys) => nparameters(sys)
        SystemBackend.AffineChart(sys) => nparameters(sys)
        SystemBackend.Sliced(sys) => nparameters(sys)
        SystemBackend.Randomized(sys) => nparameters(sys)
        SystemBackend.Composed(sys) => nparameters(sys)
        SystemBackend.BoundParameter(sys) => nparameters(sys)
        SystemBackend.StartPair(sys) => nparameters(sys)
    end
end

function evaluate!(
        u::FSVec{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Interpreted(sys) => evaluate!(u, sys, x, p)
        SystemBackend.CompiledEval(sys) => evaluate!(u, sys, x, p)
        SystemBackend.CompiledAll(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Composed(sys) => evaluate!(u, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate!(u, sys, x, p)
        SystemBackend.StartPair(sys) => evaluate!(u, sys, x, p)
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Interpreted(sys) => evaluate!(u, sys, x, p)
        SystemBackend.CompiledEval(sys) => evaluate!(u, sys, x, p)
        SystemBackend.CompiledAll(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Composed(sys) => evaluate!(u, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate!(u, sys, x, p)
        SystemBackend.StartPair(sys) => evaluate!(u, sys, x, p)
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexDF64}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Interpreted(sys) => evaluate!(u, sys, x, p)
        SystemBackend.CompiledEval(sys) => evaluate!(u, sys, x, p)
        SystemBackend.CompiledAll(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Composed(sys) => evaluate!(u, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate!(u, sys, x, p)
        SystemBackend.StartPair(sys) => evaluate!(u, sys, x, p)
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Interpreted(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.CompiledEval(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.CompiledAll(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Composed(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.StartPair(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
    end
    return nothing
end

for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval begin
        function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Interpreted(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.CompiledEval(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.CompiledAll(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Composed(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.StartPair(sys) => taylor!(u, v, sys, tx, p)
            end
            return nothing
        end

        function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Interpreted(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.CompiledEval(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.CompiledAll(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Composed(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.StartPair(sys) => taylor!(u, v, sys, tx, tp)
            end
            return nothing
        end
    end
end
