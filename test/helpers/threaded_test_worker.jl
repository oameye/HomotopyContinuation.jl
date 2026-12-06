# Workers are single-threaded, since the parallelism of a run comes from its
# worker processes. A test file whose subject is multi-threaded execution asserts
# `THREADED_MARKER`, and that assertion is what routes it to a worker with
# `TEST_THREADS` threads, so a file cannot need threads without being routed.
using Malt: Malt
using ParallelTestRunner: addworker

const THREADED_MARKER = "@test Threads.nthreads() > 1"

# Two threads are enough for tasks to interleave. With at most two threaded
# workers alive, a run uses at most two threads more than its job count.
const TEST_THREADS = 2
const MAX_THREADED_WORKERS = 2

# The `test_worker` hook of `ParallelTestRunner.runtests` for the test files in
# `testdir`. ParallelTestRunner stops a custom worker after its one test, and the
# slot it holds frees when its process exits.
function threaded_test_worker(testdir::String)
    slots = Base.Semaphore(MAX_THREADED_WORKERS)
    return function (test::String)
        source = read(joinpath(testdir, test * ".jl"), String)
        occursin(THREADED_MARKER, source) || return nothing
        Base.acquire(slots)
        worker = try
            addworker(;
                exeflags = ["--threads=$TEST_THREADS"], color = get(stdout, :color, false),
            )
        catch
            Base.release(slots)
            rethrow()
        end
        Threads.@spawn begin
            while Malt.isrunning(worker)
                sleep(0.1)
            end
            Base.release(slots)
        end
        return worker
    end
end
