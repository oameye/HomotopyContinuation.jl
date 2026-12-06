function support_coefficients(
        polys::AbstractVector{Expression},
        variables::AbstractVector{Expression},
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}}
    supports = Vector{Matrix{Int32}}(undef, length(polys))
    coeffs = Vector{Vector{ComplexF64}}(undef, length(polys))
    for (k, p) in enumerate(polys)
        supports[k], coeffs[k] = exponents_coefficients(p, variables)
    end
    return supports, coeffs
end

# A zero column of a support is a constant term.
function has_zero_column(A::Matrix{Int32})::Bool
    @inbounds for j in 1:size(A, 2)
        all_zero = true
        for i in 1:size(A, 1)
            if !iszero(A[i, j])
                all_zero = false
                break
            end
        end
        all_zero && return true
    end
    return false
end
