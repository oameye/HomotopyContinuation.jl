# Slices, witness sets and numerical algebraic geometry

const GEOMETRY = (
    :slice_solve,
    :slice_solve_projective,
    :result_iterator_lazy,
    :witness_set_build,
    :membership,
    :trace_test,
    :regeneration,
    :regeneration_unsorted,
    :intersection,
    :decomposition,
    :subspace_geometry,
)

function run(::Val{:slice_solve})
    F, L = conic_and_line()
    return solve(slice(F, L), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function run(::Val{:slice_solve_projective})
    @polyvar x y z
    F = System([x^2 + y^2 - z^2]; variables = [x, y, z])
    Random.seed!(6)
    L = rand_subspace(3; codim = 1, linear = true)
    return solve(slice(F, L), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function run(::Val{:result_iterator_lazy})
    F, L = conic_and_line()
    ri = result_iterator(slice(F, L), TotalDegree(); seed = SEED)
    return first(ri), Result(restrict(ri, select_paths(is_real, ri)))
end

function sphere_witness_set()
    @polyvar x y z
    F = System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z])
    return solve(F, Witness(; dim = 2); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

run(::Val{:witness_set_build}) = sphere_witness_set()

function run(::Val{:membership})
    W = sphere_witness_set()
    return membership(
        ComplexF64[0.6, 0.8, 0.0], W, Membership(); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:trace_test})
    @polyvar z[1:3]
    Q = System([z[1]^4 + 2z[2]^4 + 3z[3]^4 + z[1] * z[2] - 1]; variables = z)
    W = solve(Q, Witness(); executor = SerialExecutor(), seed = UInt32(5), show_progress = false)
    return trace_residual(trace_test(W, Witness(); seed = UInt32(1)))
end

function sphere_and_plane()
    @polyvar x y z
    return System([(x^2 + y^2 + z^2 - 1) * (x - 0.5), (x^2 + y^2 + z^2 - 1) * (y - 0.5)]; variables = [x, y, z])
end

run(::Val{:regeneration}) = map(
    W -> (undecided_points(W), undecided_queries(W), nlost_paths(W), return_code(W)),
    solve(sphere_and_plane(), Regeneration(); executor = SerialExecutor(), seed = SEED, show_progress = false),
)
run(::Val{:regeneration_unsorted}) = solve(
    sphere_and_plane(),
    Regeneration(; sorted = EquationSorting.UNSORTED); executor = SerialExecutor(), seed = SEED, show_progress = false,
)

function run(::Val{:intersection})
    @polyvar x y z
    W = solve(
        System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z]),
        Witness(); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
    return intersect(W, x + y + z - 1, Intersection(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function run(::Val{:decomposition})
    N = solve(
        sphere_and_plane(), Decomposition(Regeneration()); executor = SerialExecutor(), seed = SEED,
    )
    return N, return_code(N), nlost_paths(N)
end

function run(::Val{:subspace_geometry})
    Random.seed!(15)
    A = rand_subspace(4; dim = 2)
    B = rand_subspace(4; dim = 2)
    u = randn(ComplexF64, dim(A))
    x = coord_change(A, SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC, u)
    path = geodesic(A, B)
    return (
        coord_change(A, SubspaceCoords.EXTRINSIC, SubspaceCoords.INTRINSIC, x), translate(A, ones(ComplexF64, codim(A))), path(0.5),
        geodesic_distance(A, B), intrinsic(A), extrinsic(B), codim(A), ambient_dim(B),
    )
end
