using Test
using DoubleDoubles: DoubleDoubles
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(DoubleDoubles; persistent_tasks = VERSION >= v"1.11")
end
