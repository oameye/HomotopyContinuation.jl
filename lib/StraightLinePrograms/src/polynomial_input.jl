# Canonical order is creation order, which DynamicPolynomials exposes as the reverse
# of `isless`.
@inline function lt_variable(a, b)
    if applicable(isless, a, b)
        return isless(b, a)
    end
    return string(Symbol(a)) < string(Symbol(b))
end

function append_unique!(
        acc::Vector{V}, seen::Set{V}, items::AbstractVector,
    )::Vector{V} where {V}
    for v in items
        v in seen && continue
        push!(seen, v)
        push!(acc, v)
    end
    return acc
end

@noinline function collect_variables(polys)
    Base.@nospecialize polys
    all_vars = empty(MP.variables(first(polys)))
    seen = Set(all_vars)
    for poly in polys
        append_unique!(all_vars, seen, MP.variables(poly))
    end
    stable_sort!(all_vars, lt_variable)
    return all_vars
end

# `MP.variables` is undefined on `MP.RationalPoly`. `parameters` are matched by name
# since they may arrive as MP variables or as `Expression`s.
"""
    rational_variables(polys, parameters) -> Vector

The variables of the numerators and denominators of the rational functions `polys`, in MultivariatePolynomials order, other than `parameters`.
"""
@noinline function rational_variables(polys, parameters)
    Base.@nospecialize polys parameters
    all_vars = empty(MP.variables(numerator(first(polys))))
    seen = Set(all_vars)
    for p in polys
        append_unique!(all_vars, seen, MP.variables(numerator(p)))
        append_unique!(all_vars, seen, MP.variables(denominator(p)))
    end
    stable_sort!(all_vars, lt_variable)
    isempty(parameters) && return all_vars
    param_names = Set{Symbol}(Symbol(p) for p in parameters)
    filter!(v -> !(Symbol(v) in param_names), all_vars)
    return all_vars
end

"""
    effective_variables_excluding(polys, parameters) -> Vector

The variables of the MultivariatePolynomials polynomials `polys` in creation order, other than `parameters`.
"""
@noinline function effective_variables_excluding(polys, parameters)
    Base.@nospecialize polys parameters
    all_vars = collect_variables(polys)
    if isempty(parameters)
        return collect(all_vars)
    end
    param_set = Set(parameters)
    vars = empty(all_vars)
    for v in all_vars
        v in param_set && continue
        push!(vars, v)
    end
    return vars
end

"""
    as_variables(vars) -> Vector{Expression}

`vars` as [`Expression`](@ref) variables, converting MultivariatePolynomials variables by name.
"""
function as_variables(vars::AbstractVector)::Vector{Expression}
    Base.@nospecialize vars
    out = Vector{Expression}(undef, length(vars))
    for (i, v) in enumerate(vars)
        out[i] = v isa Expression ? v : polynomial_variable(v)
    end
    return out
end

as_variables(vars::Vector{Expression})::Vector{Expression} = vars

"""
    as_expressions(polys) -> Vector{Expression}

`polys`, MultivariatePolynomials polynomials or [`Expression`](@ref)s, converted to `Expression`s.
"""
function as_expressions(polys::AbstractVector)::Vector{Expression}
    Base.@nospecialize polys
    out = Vector{Expression}(undef, length(polys))
    for (i, p) in enumerate(polys)
        out[i] = convert(Expression, p)
    end
    return out
end
