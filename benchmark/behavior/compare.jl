# Diff two behavior summaries written by `summarize.jl` and exit nonzero on a
# failing difference.
#
#   julia benchmark/behavior/compare.jl <base.toml> <head.toml> [--rtol=1e-8] [--steps-rtol=0]
#
# `exact` facts must be equal. A step count may move by `--steps-rtol` relative
# to its base value; every moved count is listed either way. `approx` values and
# the points of each `sets` multiset match when their infinity-norm distance is
# at most `rtol * max(1, norm)`. A workload that only head runs is reported but
# does not fail.

using TOML: TOML

function option(name, default)
    for arg in ARGS
        startswith(arg, "--$name=") && return parse(Float64, split(arg, '='; limit = 2)[2])
    end
    return default
end

const FILES = filter(arg -> !startswith(arg, "--"), ARGS)
length(FILES) == 2 || error("usage: compare.jl <base.toml> <head.toml> [--rtol=x] [--steps-rtol=x]")
const RTOL = option("rtol", 1.0e-8)
const STEPS_RTOL = option("steps-rtol", 0.0)

floats(v) = Float64[x for x in v]
inf_norm(v) = isempty(v) ? 0.0 : maximum(abs, v)

function isclose(a, b)
    length(a) == length(b) || return false
    for (x, y) in zip(a, b)
        isnan(x) && isnan(y) && continue
        x == y && continue
        abs(x - y) <= RTOL * max(1.0, inf_norm(a), inf_norm(b)) || return false
    end
    return true
end

# Greedy nearest matching; within the tolerance the points of a solution set are
# separated far more than they are perturbed, so greedy agrees with optimal.
function unmatched(base, head)
    left = [floats(p) for p in head]
    lost = Vector{Float64}[]
    for p in base
        i = findfirst(q -> isclose(p, q), left)
        i === nothing ? push!(lost, floats(p)) : deleteat!(left, i)
    end
    return lost, left
end

steps_moved(a::Integer, b::Integer) = a != b
steps_moved(a, b) = length(a) != length(b) || any(steps_moved(x, y) for (x, y) in zip(a, b))

function steps_fail(a::Integer, b::Integer)
    a == b && return false
    return abs(a - b) > STEPS_RTOL * max(abs(a), 1)
end
steps_fail(a, b) = length(a) != length(b) || any(steps_fail(x, y) for (x, y) in zip(a, b))

short(x) = (s = repr(x); length(s) > 160 ? s[1:157] * "..." : s)

function compare_workload(base, head)
    failures, notes = String[], String[]
    kinds = union(keys(base), keys(head))
    for kind in sort!(collect(kinds))
        b, h = get(base, kind, Dict()), get(head, kind, Dict())
        for k in sort!(collect(union(keys(b), keys(h))))
            if !haskey(b, k) || !haskey(h, k)
                push!(failures, "$kind $k: only in $(haskey(b, k) ? "base" : "head")")
                continue
            end
            x, y = b[k], h[k]
            if kind == "exact"
                x == y || push!(failures, "exact $k: $(short(x)) => $(short(y))")
            elseif kind == "steps"
                steps_moved(x, y) || continue
                line = "steps $k: $(short(x)) => $(short(y))"
                steps_fail(x, y) ? push!(failures, line) : push!(notes, line)
            elseif kind == "approx"
                isclose(floats(x), floats(y)) ||
                    push!(failures, "approx $k: $(short(x)) => $(short(y))")
            else
                lost, gained = unmatched(x, y)
                isempty(lost) && isempty(gained) && continue
                push!(
                    failures,
                    "sets $k: $(length(x)) => $(length(y)) points, " *
                        "unmatched base $(short(lost)), unmatched head $(short(gained))",
                )
            end
        end
    end
    return failures, notes
end

base, head = TOML.parsefile(FILES[1]), TOML.parsefile(FILES[2])
nfailures = 0
if base["julia"] != head["julia"]
    println("Julia versions differ: base $(base["julia"]), head $(head["julia"])")
    nfailures += 1
end
names = sort!(filter(!=("julia"), collect(union(keys(base), keys(head)))))
for name in names
    if !haskey(head, name)
        println("FAIL $name: workload missing from head")
        global nfailures += 1
        continue
    elseif !haskey(base, name)
        println("NEW  $name: workload only in head")
        continue
    end
    failures, notes = compare_workload(base[name], head[name])
    isempty(failures) && isempty(notes) && continue
    println(isempty(failures) ? "STEP " : "FAIL ", name)
    foreach(line -> println("    ", line), failures)
    foreach(line -> println("    (within --steps-rtol) ", line), notes)
    global nfailures += length(failures)
end
println(
    nfailures == 0 ? "No behavioral difference" : "$nfailures failing difference(s)",
    " in $(length(names)) workloads (rtol = $RTOL, steps-rtol = $STEPS_RTOL)",
)
exit(nfailures == 0 ? 0 : 1)
