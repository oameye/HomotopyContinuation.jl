# The ordinary certification suite. The static contracts in `quality/` run in the
# Quality workflow instead, like the main package's.
using HomotopyContinuationCertification
using ParallelTestRunner: ParallelTestRunner, find_tests

include(joinpath(@__DIR__, "..", "..", "..", "test", "helpers", "threaded_test_worker.jl"))

testsuite = find_tests(@__DIR__)
filter!(entry -> !startswith(first(entry), "quality/"), testsuite)
ParallelTestRunner.runtests(
    HomotopyContinuationCertification, ARGS;
    testsuite, test_worker = threaded_test_worker(@__DIR__),
)
