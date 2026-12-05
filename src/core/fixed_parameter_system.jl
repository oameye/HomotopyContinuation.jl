"""
    fix_parameters(F::System, p::AbstractVector{<:Number}) -> System
    fix_parameters(C::CompositionSystem, p::AbstractVector{<:Number}) -> FixedParameterSystem

The system with its parameters fixed at the values `p`, accepted by every route
that requires a parameter-free system.

```julia
@polyvar x y a b
F = System([x^2 - a, x * y - a + b]; variables = [x, y], parameters = [a, b])
solve(fix_parameters(F, [2, 4]), TotalDegree())
```

A `System` has its values substituted into the equations, which keeps the tracked
tapes one evaluator hop shorter and is what the routes reading the support or the
equations (polyhedral, witness sets) need. A composition has no equations to
substitute into and binds them instead.
"""
function fix_parameters(F::System, p::AbstractVector{<:Number})
    values = parameter_values(F, p)
    # Not named `variables`: the local would shadow the getter on its own rhs.
    vars = collect(variables(F))
    groups = variable_groups(F)
    polys = substitute_parameters(expressions(F), collect(parameters(F)), values)
    isempty(groups) && return System(polys; variables = vars, compile = compile_mode(F))
    return System(
        polys; variables = vars, compile = compile_mode(F),
        variable_groups = [vars[g] for g in groups],
    )
end

substitute_parameters(
    polys::FSVec{Expression}, params::Vector{Expression}, pc::Vector{ComplexF64},
)::Vector{Expression} = [subs(f, params => pc) for f in polys]

function parameter_values(
        F, p::AbstractVector{<:Number},
    )::Vector{ComplexF64}
    np = nparameters(F)
    np == 0 && throw(
        ArgumentError(
            "Parameter values were given, but the system has no parameters.",
        ),
    )
    length(p) == np || throw(
        ArgumentError(
            "The number of parameter values ($(length(p))) does not match the " *
                "number of parameters ($np).",
        ),
    )
    return Vector{ComplexF64}(p)
end

"""
    FixedParameterSystem(F, p::AbstractVector{<:Number})

`F` with its parameters bound to `p` at the evaluator level, leaving the equations
alone. [`fix_parameters`](@ref) returns one of these for a composition, where
there are no equations to substitute into.

It has the accessors of a system: [`variables`](@ref) and [`nvariables`](@ref)
are those of `F`, [`parameters`](@ref) is empty and [`nparameters`](@ref) is
zero, and `size` is that of `F`. It is accepted by [`evaluate`](@ref),
[`jacobian`](@ref) and [`newton`](@ref).
"""
struct FixedParameterSystem{S <: SystemLike}
    system::S
    parameters::Vector{ComplexF64}

    function FixedParameterSystem(
            F::S, p::AbstractVector{<:Number},
        )::FixedParameterSystem{S} where {S <: SystemLike}
        return new{S}(F, parameter_values(F, p))
    end
end

fix_parameters(C::CompositionSystem, p::AbstractVector{<:Number})::FixedParameterSystem =
    FixedParameterSystem(C, p)

# Rebuilt per worker: the bound evaluator owns mutable tapes that must not be shared.
clone_system_evaluator(F::FixedParameterSystem)::SystemEvaluator =
    bound_evaluator(clone_system_evaluator(F.system), F.parameters)

# Parameter values change neither the degrees in the variables nor the shape.
degrees(F::FixedParameterSystem)::Vector{Int} = degrees(F.system)
nvariables(F::FixedParameterSystem)::Int = nvariables(F.system)
nparameters(::FixedParameterSystem)::Int = 0
variables(F::FixedParameterSystem)::Vector{Expression} =
    collect(Expression, variables(F.system))
parameters(::FixedParameterSystem)::Vector{Expression} = Expression[]
@inline with_system_shape(f::F, S::FixedParameterSystem) where {F} =
    with_system_shape(f, S.system)
Base.size(F::FixedParameterSystem)::Tuple{Int, Int} = size(F.system)
# Conservative: binding values can only create homogeneity, never destroy it.
is_homogeneous(F::FixedParameterSystem)::Bool = is_homogeneous(F.system)

"""
    CloneableSystem

Input a solve route can clone a fresh parameter-free `SystemEvaluator` from.
"""
const CloneableSystem = Union{System, CompositionSystem, FixedParameterSystem}

bound_evaluator(
    inner::SystemEvaluator, p::AbstractVector{<:Number},
)::SystemEvaluator = SystemEvaluator(BoundParameterSystem(inner, p))

# `F(x; p)` with `p` frozen, as a parameter-free `AbstractSystem`.
struct BoundParameterSystem <: AbstractSystem
    system::SystemEvaluator
    p::FSVec{ComplexF64}
end

BoundParameterSystem(system::SystemEvaluator, p::AbstractVector{<:Number}) =
    BoundParameterSystem(system, FSVec{ComplexF64}(Vector{ComplexF64}(p)))

clone_system(F::BoundParameterSystem)::BoundParameterSystem =
    BoundParameterSystem(clone_system_evaluator(F.system), F.p)

Base.size(F::BoundParameterSystem)::Tuple{Int, Int} = size(F.system)
nparameters(::BoundParameterSystem)::Int = 0

# The ignored argument below is the wrapper's own (empty) parameter vector.
function evaluate!(
        u::FSVec{T}, F::BoundParameterSystem,
        x::FSVec{S}, ::FSVec{ComplexF64},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, S <: Union{T, ComplexDF64}}
    evaluate!(u, F.system, x, F.p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::BoundParameterSystem,
        x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
    )::Nothing
    evaluate_and_jacobian!(u, U, F.system, x, F.p)
    return nothing
end

# A frozen `p` has the series `p + 0t + …`, so both parameter forms take the
# constant call on the wrapped system.
for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval function taylor!(
            u::FSVec{ComplexF64}, v::Val{$K}, F::BoundParameterSystem,
            tx::TaylorVector{$N, ComplexF64}, ::FSVec{ComplexF64},
        )::Nothing
        taylor!(u, v, F.system, tx, F.p)
        return nothing
    end

    @eval function taylor!(
            u::FSVec{ComplexF64}, v::Val{$K}, F::BoundParameterSystem,
            tx::TaylorVector{$N, ComplexF64}, ::TaylorVector{$N, ComplexF64},
        )::Nothing
        taylor!(u, v, F.system, tx, F.p)
        return nothing
    end
end
