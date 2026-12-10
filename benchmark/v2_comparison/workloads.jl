# Shared mathematical workload specifications for isolated v2 vs v3 differential
# benchmarking. Built purely with DynamicPolynomials and Random so both v2 and
# v3 workers solve identical polynomial systems.

module V2ComparisonWorkloads

using DynamicPolynomials: @polyvar
using Random: MersenneTwister

const SEED = UInt32(0x1234)

const ALL_CASES = (
    :total_degree_katsura4,
    :total_degree_katsura5,
    :polyhedral_cyclic5,
    :polyhedral_cyclic6,
    :parameter_continuation_katsura4,
    :monodromy_katsura3,
    :certify_katsura4,
)

function katsura_equations(vars, n::Int)
    eqs = [vars[1] + sum(2 * vars[i] for i in 2:(n + 1)) - 1]
    for l in 0:(n - 1)
        eq = -vars[l + 1]
        for i in (-n):n
            j = l - i
            abs(j) <= n && (eq += vars[abs(i) + 1] * vars[abs(j) + 1])
        end
        push!(eqs, eq)
    end
    return eqs
end

function katsura_spec(n::Int)
    @polyvar x[1:(n + 1)]
    return (katsura_equations(x, n), collect(x))
end

function parametric_katsura_spec(n::Int)
    @polyvar x[1:(n + 1)] p[1:(n + 1)]
    eqs = katsura_equations(x, n)
    peqs = [eqs[i] + p[i] for i in 1:(n + 1)]
    return (peqs, collect(x), collect(p))
end

function cyclic_spec(n::Int)
    @polyvar z[1:n]
    eqs = [
        sum(prod(z[(k - 1) % n + 1] for k in j:(j + m)) for j in 1:n)
            for m in 0:(n - 2)
    ]
    push!(eqs, prod(z) - 1)
    return (eqs, collect(z))
end

function parameter_pair(n::Int, seed::Int)
    rng = MersenneTwister(seed)
    p0 = randn(rng, ComplexF64, n)
    p1 = randn(rng, ComplexF64, n)
    return (p0, p1)
end

end
