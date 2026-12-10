using Test
using Aqua
using HomotopyContinuation
using StraightLinePrograms: Expression

# `Expression` comes from the sibling package StraightLinePrograms, so the methods
# of foreign functions that take it are this package's own.
@testset "Aqua.jl" begin
    Aqua.test_all(HomotopyContinuation; piracies = (; treat_as_own = [Expression]))
end
