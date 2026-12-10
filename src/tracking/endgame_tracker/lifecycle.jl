function reset_state!(state::EndgameState)::Nothing
    state.code = EndgameCode.TRACKING
    state.in_endgame = false
    state.in_singular_endgame = false
    state.winding_number = 0
    fill!(state.solution, zero(ComplexF64))
    state.accuracy = NaN
    state.cond = 1.0
    state.singular = false
    state.steps_eg = 0
    state.ext_steps_eg_start = typemax(Int)
    state.jump_to_zero_attempted = (false, false)
    fill!(state.at_inf_starts, NaN)
    fill!(state.at_inf_abs_coords, NaN)
    fill!(state.at_inf_conds, NaN)
    fill!(state.at_inf_active, false)
    for s in state.samples
        fill!(s.data, zero(ComplexF64))
    end
    fill!(state.sample_times, 0.0)
    fill!(state.sample_conds, 0.0)
    state.singular_steps = 0
    fill!(state.prediction, zero(ComplexF64))
    fill!(state.prev_prediction, zero(ComplexF64))
    fill!(state.best_singular, zero(ComplexF64))
    state.best_singular_accuracy = Inf
    state.best_singular_winding = 0
    fill!(state.col_scaling, 0.0)
    return nothing
end

function tracker_code_to_endgame_code(code::TrackerCode.T)::EndgameCode.T
    if code == TrackerCode.TRACKER_SUCCESS
        return EndgameCode.SUCCESS
    elseif code == TrackerCode.TERMINATED_MAX_STEPS
        return EndgameCode.TERMINATED_MAX_STEPS
    elseif code == TrackerCode.TERMINATED_ACCURACY_LIMIT
        return EndgameCode.TERMINATED_ACCURACY_LIMIT
    elseif code == TrackerCode.TERMINATED_INVALID_STARTVALUE
        return EndgameCode.TERMINATED_INVALID_STARTVALUE
    elseif code == TrackerCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
        return EndgameCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
    elseif code == TrackerCode.TERMINATED_STEP_SIZE_TOO_SMALL
        return EndgameCode.TERMINATED_STEP_SIZE_TOO_SMALL
    else
        return EndgameCode.TERMINATED_MAX_STEPS
    end
end

function init!(
        eg::EndgameTracker,
        x₀::AbstractVector{<:Number},
        t₁::ComplexF64 = complex(1.0),
        t₀::ComplexF64 = complex(0.0),
        ω::Float64 = NaN,
        μ::Float64 = NaN,
        extended_precision::Bool = false,
        max_initial_step_size::Float64 = Inf,
        keep_steps::Bool = false,
    )::EndgameCode.T
    reset_state!(eg.state)
    init!(eg.val)

    tracker_code = init!(
        eg.tracker, x₀, t₁, t₀, ω, μ, extended_precision, max_initial_step_size,
        keep_steps,
    )
    if tracker_code != TrackerCode.TRACKING
        copyto!(eg.state.solution, eg.tracker.state.x)
        eg.state.accuracy = eg.tracker.state.accuracy
        eg.state.cond = eg.tracker.state.cond_J_ẋ
        eg.state.code = tracker_code_to_endgame_code(tracker_code)
        return eg.state.code
    end

    return eg.state.code
end

function tracking_stopped!(eg::EndgameTracker)::Nothing
    state = eg.state
    ts = eg.tracker.state
    opts = eg.options

    state.accuracy = ts.accuracy

    if ts.code == TrackerCode.TRACKER_SUCCESS && state.accuracy > 1.0e-14
        state.accuracy = refine!(
            eg.tracker, ts.x, ts.segment.t, state.accuracy, 1.0e-14, opts.refine_steps,
        )
    end

    copyto!(state.solution, ts.x)

    # The singular endgame hands a path back before its acceptance test fires, so a
    # better singular prediction beats the tracker's endpoint. A winding-number-one
    # prediction is better only once Newton has refined it, and never better than an
    # endpoint the tracker refined to `singular_accuracy`, since Newton from the
    # prediction may have converged to a neighbouring root.
    if ts.code == TrackerCode.TRACKER_SUCCESS &&
            state.best_singular_accuracy < state.accuracy &&
            (state.best_singular_winding > 1 || !(state.accuracy <= opts.singular_accuracy))
        tracker_accuracy = state.accuracy
        tracker_winding = state.winding_number
        copyto!(state.solution, state.best_singular)
        state.accuracy = state.best_singular_accuracy
        state.winding_number = state.best_singular_winding
        state.singular = state.best_singular_winding > 1
        if !state.singular
            refine_prediction!(eg)
            if !(state.accuracy < tracker_accuracy)
                copyto!(state.solution, ts.x)
                state.accuracy = tracker_accuracy
                state.winding_number = tracker_winding
            end
        end
    end

    if ts.code == TrackerCode.TRACKER_SUCCESS
        @inbounds for i in eachindex(state.col_scaling)
            state.col_scaling[i] = ts.norm.weights[i]
        end
        # The tracker's Jacobian is at its last t > 0; classification needs it at t = 0.
        ws = ts.jacobian.workspace
        evaluate_and_jacobian!(
            eg.tracker.corrector.r, ws.A, eg.tracker.homotopy,
            state.solution, complex(0.0),
        )

        res = max_relative_residual(eg.tracker.corrector.r, ws.A, state.col_scaling)
        if isnan(res)
            state.code = EndgameCode.TERMINATED_ACCURACY_LIMIT
            return nothing
        elseif res > opts.max_residual
            state.code = EndgameCode.AT_INFINITY
            return nothing
        end

        updated!(ws)
        factorize!(ws)
        state.cond = scaled_cond(ws, state.col_scaling)
        state.singular || classify_endpoint!(eg, ws)
    end

    if ts.code == TrackerCode.TERMINATED_MAX_STEPS && check_at_infinity_at_giveup!(eg)
        return nothing
    end

    state.code = tracker_code_to_endgame_code(ts.code)
    return nothing
end

# A prediction's accuracy estimates its extrapolation error, which Newton at `t = 0`
# replaces with the size of its last update. The prediction can start outside the
# region where Newton converges quadratically, where an update need not shrink, so
# every step is taken.
const PREDICTION_REFINE_STEPS = 10

function refine_prediction!(eg::EndgameTracker)::Nothing
    μ = Inf
    for _ in 1:PREDICTION_REFINE_STEPS
        μ = refine!(eg.tracker, eg.state.solution, complex(0.0), Inf, 1.0e-14, 0)
        isfinite(μ) && μ > 1.0e-14 || break
    end
    eg.state.accuracy = μ
    return nothing
end

# Decides whether an endpoint not shown singular by its winding number is singular,
# with `state.cond` its double-precision condition number at `ws`.
function classify_endpoint!(eg::EndgameTracker, ws::MatrixWorkspace)::Nothing
    state = eg.state
    opts = eg.options
    if state.cond > HIGH_PRECISION_COND
        factorize!(ws)
        classify_in_double_double!(
            state, eg.precision, eg.tracker.homotopy, ws, eg.tracker.state.norm,
            opts.singular_cond,
        )
    end
    state.singular = !(state.cond <= opts.singular_cond) ||
        !(state.accuracy <= opts.singular_accuracy)
    return nothing
end
