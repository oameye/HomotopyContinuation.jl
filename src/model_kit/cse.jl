# A 1:1 port of SymEngine's cse.cpp two-phase algorithm:
#   Phase 1 (opt_cse): factor common arguments in Add/Mul nodes
#   Phase 2 (tree_cse): eliminate repeated subexpressions
#
# Reference: https://github.com/symengine/symengine/blob/master/symengine/cse.cpp

struct FuncArgTracker
    value_numbers::Dict{Int32, Int32}
    value_number_to_value::Vector{Int32}
    arg_to_funcset::Vector{Set{Int32}}
    func_to_argset::Vector{Set{Int32}}
end

function FuncArgTracker(
        funcs::Vector{Pair{Int32, Vector{Int32}}},
    )::FuncArgTracker
    value_numbers = Dict{Int32, Int32}()
    value_number_to_value = Int32[]
    arg_to_funcset = Set{Int32}[]
    func_to_argset = Set{Int32}[]

    resize!(arg_to_funcset, length(funcs))
    for i in eachindex(arg_to_funcset)
        arg_to_funcset[i] = Set{Int32}()
    end

    for (func_i, (_, func_args)) in enumerate(funcs)
        func_argset = Set{Int32}()
        for func_arg in func_args
            arg_number = get_or_add_value_number!(
                value_numbers, value_number_to_value, arg_to_funcset, func_arg,
            )
            push!(func_argset, arg_number)
            push!(arg_to_funcset[arg_number], Int32(func_i))
        end
        push!(func_to_argset, func_argset)
    end

    return FuncArgTracker(value_numbers, value_number_to_value, arg_to_funcset, func_to_argset)
end

function get_or_add_value_number!(
        value_numbers::Dict{Int32, Int32},
        value_number_to_value::Vector{Int32},
        arg_to_funcset::Vector{Set{Int32}},
        value::Int32,
    )::Int32
    existing = get(value_numbers, value, Int32(0))
    if existing != Int32(0)
        return existing
    end
    push!(value_number_to_value, value)
    push!(arg_to_funcset, Set{Int32}())
    vn = Int32(length(value_number_to_value))
    value_numbers[value] = vn
    return vn
end

pair_arg_count(p::Pair{Int32, Vector{Int32}})::Int = length(p.second)

@inline function candidate_lt(a::Int32, b::Int32, candidate_counts::Dict{Int32, Int32})::Bool
    count_a = candidate_counts[a]
    count_b = candidate_counts[b]
    return count_a < count_b || (count_a == count_b && a < b)
end

# C++ std::set iterates in sorted order and Julia's Set does not, so the order is sorted explicitly to match SymEngine.
function get_args_in_value_order(
        tracker::FuncArgTracker,
        argset::Union{Set{Int32}, Vector{Int32}},
    )::Vector{Int32}
    sorted = stable_sort!(collect(Int32, argset), isless)
    return Int32[tracker.value_number_to_value[i] for i in sorted]
end

function stop_arg_tracking!(tracker::FuncArgTracker, func_i::Int32)::Nothing
    for arg in tracker.func_to_argset[func_i]
        delete!(tracker.arg_to_funcset[arg], func_i)
    end
    return nothing
end

function get_common_arg_candidates(
        tracker::FuncArgTracker,
        argset::Set{Int32},
        min_func_i::Int32,
    )::Dict{Int32, Int32}
    count_map = Dict{Int32, Int32}()

    # SymEngine sorts funcsets by size for performance.
    funcsets = [tracker.arg_to_funcset[arg] for arg in argset]
    stable_sort_by!(funcsets, length)

    for funcset in funcsets
        for func_i in funcset
            func_i > min_func_i || continue
            count_map[func_i] = get(count_map, func_i, Int32(0)) + Int32(1)
        end
    end

    filter!(p -> p.second >= Int32(2), count_map)
    return count_map
end

function get_subset_candidates(
        tracker::FuncArgTracker,
        argset::Vector{Int32},
        restrict_to_funcset,
    )::Vector{Int32}
    indices = stable_sort!(collect(Int32, restrict_to_funcset), isless)
    for arg in argset
        new_indices = Int32[]
        for idx in indices
            if idx in tracker.arg_to_funcset[arg]
                push!(new_indices, idx)
            end
        end
        indices = new_indices
    end
    return indices
end

function update_func_argset!(
        tracker::FuncArgTracker,
        func_i::Int32,
        new_args::Vector{Int32},
    )::Nothing
    old_args = tracker.func_to_argset[func_i]
    new_set = Set{Int32}(new_args)

    for arg in old_args
        if !(arg in new_set)
            delete!(tracker.arg_to_funcset[arg], func_i)
        end
    end

    for arg in new_set
        if !(arg in old_args)
            push!(tracker.arg_to_funcset[arg], func_i)
        end
    end

    tracker.func_to_argset[func_i] = new_set
    return nothing
end

function add_to_sorted_vec!(vec::Vector{Int32}, number::Int32)::Nothing
    idx = searchsortedfirst(vec, number, Base.Order.Forward)
    if idx > length(vec) || vec[idx] != number
        insert!(vec, idx, number)
    end
    return nothing
end

function match_common_args!(
        g::SGraph,
        func_class::SFuncKind.T,
        funcs_::Vector{Int32},
        opt_subs::Dict{Int32, Int32},
    )::Nothing
    isempty(funcs_) && return nothing

    # SymEngine: funcs comes from set_as_vec(muls/adds) which iterates set_basic
    # in __cmp__ order. Then std::sort by arg count (NOT stable in C++, but the
    # input is already __cmp__-sorted, so same-size groups preserve __cmp__ order
    # in practice on most implementations).
    # We sort by __cmp__ first, then stable-sort by arg count to match.
    sort_by_hash!(g, funcs_)
    funcs = Pair{Int32, Vector{Int32}}[e => get_args(g, e) for e in funcs_]
    stable_sort_by!(funcs, pair_arg_count)

    tracker = FuncArgTracker(funcs)

    changed = Set{Int32}()

    for i_raw in 1:length(funcs)
        i = Int32(i_raw)

        candidates_counts = get_common_arg_candidates(
            tracker, tracker.func_to_argset[i], i,
        )

        # SymEngine: "This makes us try combining smaller matches first."
        candidates = stable_sort!(
            collect(keys(candidates_counts)),
            (a, b) -> candidate_lt(a, b, candidates_counts),
        )

        ci = 1
        while ci <= length(candidates)
            j = candidates[ci]
            ci += 1

            com_args = stable_sort!(
                collect(intersect(tracker.func_to_argset[i], tracker.func_to_argset[j])),
                isless,
            )

            length(com_args) >= 2 || continue

            diff_i = stable_sort!(collect(setdiff(tracker.func_to_argset[i], com_args)), isless)

            local com_func_number::Int32

            if !isempty(diff_i)
                # "com_func needs to be unevaluated to allow for recursive matches."
                com_func = sfuncsym!(g, func_class, get_args_in_value_order(tracker, com_args))
                com_func_number = get_or_add_value_number!(
                    tracker.value_numbers, tracker.value_number_to_value,
                    tracker.arg_to_funcset, com_func,
                )
                add_to_sorted_vec!(diff_i, com_func_number)
                update_func_argset!(tracker, i, diff_i)
                push!(changed, i)
            else
                # SymEngine comment: "The reason this needs to be done is somewhat
                # subtle. Within tree_cse(), to_eliminate only contains expressions
                # that are seen more than once. The problem is unevaluated expressions
                # do not compare equal to the evaluated equivalent. So tree_cse()
                # won't mark funcs[i] as a CSE if we use an unevaluated version."
                com_func_number = get_or_add_value_number!(
                    tracker.value_numbers, tracker.value_number_to_value,
                    tracker.arg_to_funcset, funcs[i].first,
                )
            end

            diff_j = stable_sort!(collect(setdiff(tracker.func_to_argset[j], com_args)), isless)
            add_to_sorted_vec!(diff_j, com_func_number)
            update_func_argset!(tracker, j, diff_j)
            push!(changed, j)

            for k in get_subset_candidates(tracker, com_args, candidates[ci:end])
                diff_k = stable_sort!(collect(setdiff(tracker.func_to_argset[k], com_args)), isless)
                add_to_sorted_vec!(diff_k, com_func_number)
                update_func_argset!(tracker, k, diff_k)
                push!(changed, k)
            end
        end

        if i in changed
            opt_subs[funcs[i].first] = sfuncsym!(
                g, func_class,
                get_args_in_value_order(tracker, tracker.func_to_argset[i]),
            )
        end
        stop_arg_tracking!(tracker, i)
    end

    return nothing
end

function opts_cse_visit!(
        g::SGraph,
        expr::Int32,
        adds::Set{Int32},
        muls::Set{Int32},
        opt_subs::Dict{Int32, Int32},
        seen::Set{Int32},
    )::Nothing
    expr in seen && return nothing
    push!(seen, expr)
    k = node_kind(g, expr)
    if k == SKind.S_ADD
        for a in get_args(g, expr)
            opts_cse_visit!(g, a, adds, muls, opt_subs, seen)
        end
        push!(adds, expr)
    elseif k == SKind.S_MUL
        args = get_args(g, expr)
        for a in args
            opts_cse_visit!(g, a, adds, muls, opt_subs, seen)
        end
        if !isempty(args) && is_kind(g, args[1], SKind.S_CONST) &&
                imag(node_val(g, args[1])) == 0 && real(node_val(g, args[1])) < 0
            pos_coeff = -node_val(g, args[1])
            if length(args) == 2 && isone(pos_coeff)
                neg_expr = args[2]
            else
                if isone(pos_coeff)
                    pos_args = args[2:end]
                else
                    pos_args = copy(args)
                    pos_args[1] = sconst!(g, pos_coeff)
                end
                neg_expr = length(pos_args) == 1 ? pos_args[1] : smul!(g, pos_args)
            end
            if !is_atom(g, neg_expr)
                opt_subs[expr] = sfuncsym!(
                    g, SFuncKind.SFUNC_MUL,
                    Int32[sconst!(g, -one(ComplexF64)), neg_expr],
                )
                push!(seen, neg_expr)
                is_kind(g, neg_expr, SKind.S_MUL) && push!(muls, neg_expr)
            else
                push!(muls, expr)
            end
        else
            push!(muls, expr)
        end
    elseif k == SKind.S_POW
        b = node_arg(g, expr, 1)
        exp = node_int(g, expr)
        opts_cse_visit!(g, b, adds, muls, opt_subs, seen)
        if exp < 0
            opt_subs[expr] = sfuncsym!(
                g, SFuncKind.SFUNC_POW,
                Int32[spow!(g, b, -exp), sconst!(g, ComplexF64(-1))],
            )
        end
    elseif k == SKind.S_RPOW || k == SKind.S_NEG || k == SKind.S_UNARY
        # SNeg is our representation for SymEngine's Mul(-1, x) where neg simplifies to atom
        opts_cse_visit!(g, node_arg(g, expr, 1), adds, muls, opt_subs, seen)
    elseif k == SKind.S_FUNCSYM
        for a in get_args(g, expr)
            opts_cse_visit!(g, a, adds, muls, opt_subs, seen)
        end
    end
    return nothing
end

function opt_cse(g::SGraph, exprs::Vector{Int32})::Dict{Int32, Int32}
    opt_subs = Dict{Int32, Int32}()
    adds = Set{Int32}()
    muls = Set{Int32}()
    seen = Set{Int32}()

    for e in exprs
        opts_cse_visit!(g, e, adds, muls, opt_subs, seen)
    end

    match_common_args!(g, SFuncKind.SFUNC_ADD, sort_by_hash!(g, collect(Int32, adds)), opt_subs)
    match_common_args!(g, SFuncKind.SFUNC_MUL, sort_by_hash!(g, collect(Int32, muls)), opt_subs)

    return opt_subs
end

function find_repeated!(
        g::SGraph,
        expr::Int32,
        seen::Set{Int32},
        to_eliminate::Set{Int32},
        opt_subs::Dict{Int32, Int32},
    )::Nothing
    is_kind(g, expr, SKind.S_CONST) && return nothing
    is_kind(g, expr, SKind.S_TMP) && return nothing

    if expr in seen
        push!(to_eliminate, expr)
        return nothing
    end

    push!(seen, expr)

    actual = get(opt_subs, expr, expr)

    for arg in get_args(g, actual)
        find_repeated!(g, arg, seen, to_eliminate, opt_subs)
    end

    return nothing
end

function rebuild_expression(
        g::SGraph,
        orig_expr::Int32,
        to_eliminate::Set{Int32},
        opt_subs::Dict{Int32, Int32},
        subs::Dict{Int32, Int32},
        replacements::Vector{Pair{Int32, Int32}},
        next_id::Base.RefValue{Int},
    )::Int32
    is_atom(g, orig_expr) && return orig_expr

    sub = get(subs, orig_expr, Int32(0))
    sub != Int32(0) && return sub

    expr = get(opt_subs, orig_expr, orig_expr)

    new_expr = rebuild_children(g, expr, to_eliminate, opt_subs, subs, replacements, next_id)

    if orig_expr in to_eliminate
        next_id[] += 1
        tmp = stmp!(g, next_id[])
        subs[orig_expr] = tmp
        push!(replacements, tmp => new_expr)
        return tmp
    end

    return new_expr
end

function rebuild_children(
        g::SGraph,
        expr::Int32,
        to_eliminate::Set{Int32},
        opt_subs::Dict{Int32, Int32},
        subs::Dict{Int32, Int32},
        replacements::Vector{Pair{Int32, Int32}},
        next_id::Base.RefValue{Int},
    )::Int32
    is_atom(g, expr) && return expr
    args = get_args(g, expr)
    new_args = Vector{Int32}(undef, length(args))
    for i in eachindex(args)
        new_args[i] = rebuild_expression(
            g, args[i], to_eliminate, opt_subs, subs, replacements, next_id,
        )
    end
    return rebuild_expr(g, expr, new_args)
end

function tree_cse(
        g::SGraph,
        exprs::Vector{Int32},
        opt_subs::Dict{Int32, Int32},
    )::Tuple{Vector{Pair{Int32, Int32}}, Vector{Int32}}
    to_eliminate = Set{Int32}()
    seen = Set{Int32}()

    for e in exprs
        find_repeated!(g, e, seen, to_eliminate, opt_subs)
    end

    subs = Dict{Int32, Int32}()
    replacements = Pair{Int32, Int32}[]

    next_id = Ref(0)
    reduced_exprs = Int32[]
    for e in exprs
        push!(
            reduced_exprs,
            rebuild_expression(g, e, to_eliminate, opt_subs, subs, replacements, next_id),
        )
    end

    return replacements, reduced_exprs
end

function cse(
        g::SGraph, exprs::Vector{Int32},
    )::Tuple{Vector{Pair{Int32, Int32}}, Vector{Int32}}
    opt_subs = opt_cse(g, exprs)

    return tree_cse(g, exprs, opt_subs)
end
