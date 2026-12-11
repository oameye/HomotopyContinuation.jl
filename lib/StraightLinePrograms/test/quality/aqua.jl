using Test
using StraightLinePrograms: StraightLinePrograms
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(StraightLinePrograms; persistent_tasks = VERSION >= v"1.11")
end
