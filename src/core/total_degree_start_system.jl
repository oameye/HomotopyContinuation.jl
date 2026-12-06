struct TotalDegreeStartSystem <: AbstractSystem
    degrees::Vector{Int}
end

clone_system(F::TotalDegreeStartSystem)::TotalDegreeStartSystem =
    TotalDegreeStartSystem(copy(F.degrees))

Base.size(F::TotalDegreeStartSystem)::Tuple{Int, Int} =
    (length(F.degrees), length(F.degrees))

@inline total_degree_value(x, degree::Int) = Base.power_by_squaring(x, degree) - one(x)
@inline total_degree_jacobian_entry(x, degree::Int) =
    degree == 1 ? one(x) : degree * Base.power_by_squaring(x, degree - 1)

function evaluate!(
        u::FSVec{ComplexF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = total_degree_value(x[i], F.degrees[i])
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexDF64}, ::FSVec{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = ComplexF64(total_degree_value(x[i], F.degrees[i]))
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexDF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexDF64}, ::FSVec{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = total_degree_value(x[i], F.degrees[i])
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        F::TotalDegreeStartSystem, x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
    )::Nothing
    fill!(U, zero(ComplexF64))
    @inbounds for i in eachindex(u)
        degree = F.degrees[i]
        x_i = x[i]
        u[i] = total_degree_value(x_i, degree)
        U[i, i] = total_degree_jacobian_entry(x_i, degree)
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{K}, F::TotalDegreeStartSystem,
        tx::TaylorVector{N, ComplexF64},
        ::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Nothing where {K, N}
    @inbounds for i in eachindex(u)
        u[i] = taylor_op_pow_int(tx[i], F.degrees[i])[K]
    end
    return nothing
end
