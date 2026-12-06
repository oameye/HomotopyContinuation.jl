# Workers are single-threaded, since the parallelism of a run comes from its
# worker processes. A test file whose subject is multi-threaded execution asserts
# `THREADED_MARKER`, and that assertion is what routes it to a worker with
# `TEST_THREADS` threads, so a file cannot need threads without being routed.
using ParallelTestRunner: addworker

const THREADED_MARKER = "@test Threads.nthreads() > 1"

# Two threads are enough for tasks to interleave, and each routed file adds one
# thread to a run for as long as it is running.
const TEST_THREADS = 2

# The `test_worker` hook of `ParallelTestRunner.runtests` for the test files in
# `testdir`. ParallelTestRunner stops a custom worker after its one test.
function threaded_test_worker(testdir::String)
    return function (test::String)
        source = read(joinpath(testdir, test * ".jl"), String)
        occursin(THREADED_MARKER, source) || return nothing
        return addworker(;
            exeflags = ["--threads=$TEST_THREADS"], color = get(stdout, :color, false),
        )
    end
end
